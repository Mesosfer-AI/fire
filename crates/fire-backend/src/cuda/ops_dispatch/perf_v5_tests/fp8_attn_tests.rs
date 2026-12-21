//! Unit tests for FP8 quantization, BTHD flash attention mask forwarding, persistent
//! cuBLAS workspace teardown, and mock CUDA Muon / scaled_mm paths.

use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_uint, c_void, CStr};
use std::ptr;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use fire_types::{DType, FireError, FireResult, Shape, Strides};

use super::super::flash_attention::{is_sm75_bthd_layout, resolve_tc_attn_bwd_tile_bytes};
use super::super::muon::{required_muon_work_f32_elems, CudaMuonStepParams};
use super::super::new_mock_cuda_context;
use super::{assert_close, decode_floats, det_vals, encode_floats, TestTensor};
use crate::cuda::driver::{
    CuDevice, CuDevicePtr, CuFunction, CuModule, CuResult, CuStream, CublasHandle, CublasLtHandle,
    CublasLtMatmulAlgo, CublasLtMatmulDesc, CublasLtMatmulHeuristicResult,
    CublasLtMatmulPreference, CublasLtMatrixLayout, CublasLtSymbols, CublasOperation, CublasStatus,
    CublasSymbols, CudaRuntimeSymbols, LoadedCublas, LoadedCudaDriver, TotalMemFn,
    CUBLAS_STATUS_SUCCESS, CUDA_SUCCESS,
};
use crate::cuda::nvrtc::{NvrtcCompiler, NvrtcProgram, NvrtcResult, NvrtcSymbols, NVRTC_SUCCESS};
use crate::cuda::pool::mock_vram::mock_runtime_symbols;
use crate::cuda::{
    install_mock_device_properties, remove_mock_device_properties, resolve_cublas_workspace_bytes,
    CudaContext, CudaDeviceProperties,
};
use crate::{StorageBuffer, TensorView};

fn tv<'a>(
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

fn mock_syms_1024() -> CudaRuntimeSymbols {
    unsafe extern "system" fn count(c: *mut c_int) -> CuResult {
        // SAFETY: Valid output slot.
        unsafe { *c = 1024 };
        CUDA_SUCCESS
    }
    unsafe extern "system" fn dev(d: *mut CuDevice, o: c_int) -> CuResult {
        if !(0..1024).contains(&o) {
            return 101;
        }
        // SAFETY: Valid output slot.
        unsafe { *d = o };
        CUDA_SUCCESS
    }
    let mut s = mock_runtime_symbols();
    s.cu_device_get_count = count;
    s.cu_device_get = dev;
    s
}

#[test]
fn fp8_quantize_e4m3_e5m2_transpose_zero_and_nan_handling() -> FireResult<()> {
    let ctx = new_mock_cuda_context(865)?;
    let (rows, cols) = (35usize, 37usize);
    let vals = det_vals(rows * cols, 7, 0.75);

    for in_dt in [DType::F32, DType::F16, DType::BF16] {
        let inp = TestTensor::floats(&ctx, &[rows, cols], &vals, in_dt)?;
        for fp8_dt in [DType::F8E4M3Fn, DType::F8E5M2] {
            let (q, s) = ctx.run_fp8_quantize(inp.view(), fp8_dt, false)?;
            let (qt, st_b) = ctx.run_fp8_quantize(inp.view(), fp8_dt, true)?;
            assert_eq!(s.read_to_host_bytes()?, st_b.read_to_host_bytes()?);
            let q_b = q.read_to_host_bytes()?;
            let qt_b = qt.read_to_host_bytes()?;
            for r in 0..rows {
                for c in 0..cols {
                    assert_eq!(qt_b[c * rows + r], q_b[r * cols + c]);
                }
            }
            let inv_s = decode_floats(&s, DType::F32)[0];
            assert!(inv_s.is_finite() && inv_s > 0.0);
        }
    }

    let z = TestTensor::zeros(&ctx, &[4, 4], DType::F32)?;
    let (zq, zs) = ctx.run_fp8_quantize(z.view(), DType::F8E4M3Fn, false)?;
    assert!(zq.read_to_host_bytes()?.iter().all(|&b| b == 0));
    let exp_zero_inv = (1e-12_f64 / 448.0_f64) as f32;
    assert_eq!(
        decode_floats(&zs, DType::F32)[0].to_bits(),
        exp_zero_inv.to_bits()
    );

    let n_t = TestTensor::floats(&ctx, &[2, 2], &[1.0, -2.0, f32::NAN, 0.5], DType::F32)?;
    for fp8_dt in [DType::F8E4M3Fn, DType::F8E5M2] {
        let (nq, ns) = ctx.run_fp8_quantize(n_t.view(), fp8_dt, true)?;
        assert!(decode_floats(&ns, DType::F32)[0].is_nan());
        for b in nq.read_to_host_bytes()? {
            let v = if fp8_dt == DType::F8E4M3Fn {
                DType::f8e4m3fn_bits_to_f32(b)
            } else {
                DType::f8e5m2_bits_to_f32(b)
            };
            assert!(v.is_nan());
        }
    }
    Ok(())
}

#[test]
fn tc_attn_sm75_zero_copy_bthd_mask_forwarding_and_bf16_tile_bytes() {
    type LaunchLog = Vec<(String, Option<u32>)>;
    static NEXT_VA: AtomicU64 = AtomicU64::new(0x2_4000_0000);
    static NEXT_FN: AtomicUsize = AtomicUsize::new(0x4100);
    static REC_LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    static FN_NAMES: OnceLock<Mutex<HashMap<usize, String>>> = OnceLock::new();
    static LAUNCHES: OnceLock<Mutex<LaunchLog>> = OnceLock::new();

    fn fn_names() -> &'static Mutex<HashMap<usize, String>> {
        FN_NAMES.get_or_init(|| Mutex::new(HashMap::new()))
    }
    fn launches() -> &'static Mutex<LaunchLog> {
        LAUNCHES.get_or_init(|| Mutex::new(Vec::new()))
    }

    unsafe extern "system" fn rec_alloc(p: *mut CuDevicePtr, sz: usize) -> CuResult {
        let span = (sz as u64)
            .checked_next_multiple_of(256)
            .unwrap_or(256)
            .max(256);
        // SAFETY: Valid output slot.
        unsafe { *p = NEXT_VA.fetch_add(span, Ordering::Relaxed) };
        CUDA_SUCCESS
    }
    unsafe extern "system" fn rec_free(_: CuDevicePtr) -> CuResult {
        CUDA_SUCCESS
    }
    unsafe extern "system" fn rec_memset(_: CuDevicePtr, _: u8, _: usize) -> CuResult {
        CUDA_SUCCESS
    }
    unsafe extern "system" fn rec_total_mem(b: *mut usize, _: c_int) -> CuResult {
        // SAFETY: Valid output slot.
        unsafe { *b = 24usize * 1024 * 1024 * 1024 };
        CUDA_SUCCESS
    }
    unsafe extern "system" fn rec_get_fn(
        hf: *mut CuFunction,
        _: CuModule,
        name: *const c_char,
    ) -> CuResult {
        // SAFETY: Valid C string.
        let k = unsafe { CStr::from_ptr(name) }
            .to_string_lossy()
            .into_owned();
        let id = NEXT_FN.fetch_add(16, Ordering::Relaxed);
        fn_names().lock().unwrap().insert(id, k);
        // SAFETY: Valid output slot.
        unsafe { *hf = id as CuFunction };
        CUDA_SUCCESS
    }
    unsafe extern "system" fn rec_launch(
        f: CuFunction,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: CuStream,
        params: *mut *mut c_void,
        _: *mut *mut c_void,
    ) -> CuResult {
        let name = fn_names()
            .lock()
            .unwrap()
            .get(&(f as usize))
            .cloned()
            .unwrap_or_default();
        let idx = match name.as_str() {
            "fire_attention_sm75_fwd" => Some(17),
            "fire_attention_sm75_delta" => Some(5),
            "fire_attention_sm75_bwd" => Some(20),
            "fire_attention_sm75_dq" => Some(8),
            _ => None,
        };
        let mask = idx.and_then(|i| {
            // SAFETY: Valid kernel param slot holding `u32` `bthd_mask`.
            (!params.is_null())
                .then(|| unsafe {
                    let slot = *params.add(i);
                    (!slot.is_null()).then(|| ptr::read_unaligned(slot.cast::<u32>()))
                })
                .flatten()
        });
        launches().lock().unwrap().push((name, mask));
        CUDA_SUCCESS
    }
    unsafe extern "C" fn n_create(
        p: *mut NvrtcProgram,
        _: *const c_char,
        _: *const c_char,
        _: c_int,
        _: *const *const c_char,
        _: *const *const c_char,
    ) -> NvrtcResult {
        // SAFETY: Valid output slot.
        unsafe { *p = 0x55usize as NvrtcProgram };
        NVRTC_SUCCESS
    }
    unsafe extern "C" fn n_ok(_: NvrtcProgram, _: c_int, _: *const *const c_char) -> NvrtcResult {
        NVRTC_SUCCESS
    }
    unsafe extern "C" fn n_sz(_: NvrtcProgram, sz: *mut usize) -> NvrtcResult {
        // SAFETY: Valid output slot.
        unsafe { *sz = 12 };
        NVRTC_SUCCESS
    }
    unsafe extern "C" fn n_ptx(_: NvrtcProgram, buf: *mut c_char) -> NvrtcResult {
        let ptx = b".version 8\n\0";
        // SAFETY: Caller allocated 12 bytes.
        unsafe { ptr::copy_nonoverlapping(ptx.as_ptr(), buf.cast::<u8>(), ptx.len()) };
        NVRTC_SUCCESS
    }
    unsafe extern "C" fn n_lsz(_: NvrtcProgram, sz: *mut usize) -> NvrtcResult {
        // SAFETY: Valid output slot.
        unsafe { *sz = 0 };
        NVRTC_SUCCESS
    }
    unsafe extern "C" fn n_log(_: NvrtcProgram, _: *mut c_char) -> NvrtcResult {
        NVRTC_SUCCESS
    }
    unsafe extern "C" fn n_destroy(p: *mut NvrtcProgram) -> NvrtcResult {
        // SAFETY: Valid output slot.
        unsafe { *p = ptr::null_mut() };
        NVRTC_SUCCESS
    }

    let _ser = REC_LOCK.get_or_init(|| Mutex::new(())).lock().unwrap();
    let vram_24g = 24usize * 1024 * 1024 * 1024;
    assert_eq!(
        resolve_tc_attn_bwd_tile_bytes(32 * 6 * 512, 512, 512, true, vram_24g),
        Some(96 * 1024 * 1024)
    );
    assert_eq!(
        resolve_tc_attn_bwd_tile_bytes(32 * 6 * 512, 512, 512, false, vram_24g),
        None
    );
    assert!(is_sm75_bthd_layout(
        &[32, 6, 512, 128],
        &[6 * 512 * 128, 128, 6 * 128, 1]
    ));

    let ord = 866usize;
    struct PropsGuard(usize);
    impl Drop for PropsGuard {
        fn drop(&mut self) {
            let _ = remove_mock_device_properties(self.0);
        }
    }
    install_mock_device_properties(CudaDeviceProperties::new(
        ord,
        "Mock A100",
        8,
        0,
        vram_24g as u64,
        108,
        1024,
        32,
    ));
    let _pg = PropsGuard(ord);

    let mut syms = mock_syms_1024();
    syms.cu_mem_alloc = rec_alloc;
    syms.cu_mem_free = rec_free;
    syms.cu_memset_d8 = rec_memset;
    syms.cu_device_total_mem = Some(TotalMemFn::V2(rec_total_mem));
    syms.cu_module_get_function = rec_get_fn;
    syms.cu_launch_kernel = rec_launch;
    let driver = Arc::new(LoadedCudaDriver::from_symbols(syms));
    let nvrtc = NvrtcCompiler::from_symbols(NvrtcSymbols {
        nvrtc_create_program: n_create,
        nvrtc_compile_program: n_ok,
        nvrtc_get_ptx_size: n_sz,
        nvrtc_get_ptx: n_ptx,
        nvrtc_get_program_log_size: n_lsz,
        nvrtc_get_program_log: n_log,
        nvrtc_destroy_program: n_destroy,
    });
    let cache = std::env::temp_dir().join(format!("fire_sm75_perf_v5_{}", std::process::id()));
    let ctx = CudaContext::from_parts(ord, driver, Some(nvrtc), None, Some(cache)).unwrap();

    let (b, h, t, d) = (32usize, 6usize, 512usize, 128usize);
    let q_sh = Shape::new(&[b, h, t, d]);
    let lse_sh = Shape::new(&[b, h, t]);
    let contig_st = Strides::contiguous(&q_sh);
    let bthd_st = Strides::new(&[h * t * d, d, h * d, 1]);
    let lse_st = Strides::contiguous(&lse_sh);
    let sb = StorageBuffer::Cuda(ctx.alloc_uninit(b * h * t * d * 2).unwrap());
    let sb_lse = StorageBuffer::Cuda(ctx.alloc_uninit(b * h * t * 4).unwrap());

    launches().lock().unwrap().clear();
    assert!(ctx
        .try_run_tc_attn_fwd_sm75_for_test(
            tv(&sb, &q_sh, &bthd_st, DType::BF16),
            tv(&sb, &q_sh, &contig_st, DType::BF16),
            tv(&sb, &q_sh, &bthd_st, DType::BF16),
            None,
            1,
            0.088_388_35,
            0,
        )
        .unwrap()
        .is_some());
    assert_eq!(
        launches().lock().unwrap().as_slice(),
        &[("fire_attention_sm75_fwd".to_string(), Some(0b101))]
    );

    // BF16 B=32, H=6, T=512 fits 96 MiB <= 128 MiB -> tiled delta + bwd + dq with bthd_mask=0b01011.
    launches().lock().unwrap().clear();
    assert!(ctx
        .try_run_tc_attn_bwd_sm75_for_test(
            tv(&sb, &q_sh, &bthd_st, DType::BF16),
            tv(&sb, &q_sh, &bthd_st, DType::BF16),
            tv(&sb, &q_sh, &bthd_st, DType::BF16),
            tv(&sb, &q_sh, &contig_st, DType::BF16),
            tv(&sb, &q_sh, &contig_st, DType::BF16),
            tv(&sb_lse, &lse_sh, &lse_st, DType::F32),
            None,
            1,
            0.088_388_35,
            0,
        )
        .unwrap()
        .is_some());
    assert_eq!(
        launches().lock().unwrap().as_slice(),
        &[
            ("fire_attention_sm75_delta".to_string(), Some(0b01011)),
            ("fire_attention_sm75_bwd".to_string(), Some(0b01011)),
            ("fire_attention_sm75_dq".to_string(), Some(0b01011)),
        ]
    );

    // F16 B=32, H=6, T=512 needs 192 MiB > 128 MiB -> atomic bwd + cast (no delta/dq).
    launches().lock().unwrap().clear();
    assert!(ctx
        .try_run_tc_attn_bwd_sm75_for_test(
            tv(&sb, &q_sh, &contig_st, DType::F16),
            tv(&sb, &q_sh, &bthd_st, DType::F16),
            tv(&sb, &q_sh, &contig_st, DType::F16),
            tv(&sb, &q_sh, &contig_st, DType::F16),
            tv(&sb, &q_sh, &bthd_st, DType::F16),
            tv(&sb_lse, &lse_sh, &lse_st, DType::F32),
            None,
            1,
            0.088_388_35,
            0,
        )
        .unwrap()
        .is_some());
    let f16_log = launches().lock().unwrap().clone();
    assert_eq!(f16_log.len(), 2);
    assert_eq!(
        f16_log[0],
        ("fire_attention_sm75_bwd".to_string(), Some(0b10001))
    );
    assert_eq!(f16_log[1].0, "fire_cuda_cast_strided_p2");
}

static WS_ENV_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

#[test]
fn cublas_state_workspace_sizing_and_clean_drop_without_deadlock() -> FireResult<()> {
    const MIB: usize = 1024 * 1024;
    const GIB: usize = 1024 * 1024 * 1024;
    for (env, vram, cc, live, exp) in [
        (Some("0"), 24 * GIB, (8, 9), true, 0),
        (Some("16"), 8 * GIB, (7, 5), false, 16 * MIB),
        (Some("bogus"), 24 * GIB, (8, 0), true, 32 * MIB),
        (None, 24 * GIB, (8, 0), false, 0),
        (None, 12 * GIB, (8, 0), true, 32 * MIB),
        (None, 16 * GIB, (7, 5), true, 8 * MIB),
        (None, 24 * GIB, (7, 5), true, 32 * MIB),
        (None, 12 * GIB, (7, 5), true, 8 * MIB),
        (None, 12 * GIB, (7, 0), true, 0),
    ] {
        assert_eq!(resolve_cublas_workspace_bytes(env, vram, cc, live), exp);
    }

    static EVENTS: OnceLock<Mutex<Vec<String>>> = OnceLock::new();
    static WS_BYTES_SEEN: AtomicUsize = AtomicUsize::new(0);
    static NEXT_PTR: AtomicU64 = AtomicU64::new(0x5_0000_0000);
    fn events() -> &'static Mutex<Vec<String>> {
        EVENTS.get_or_init(|| Mutex::new(Vec::new()))
    }

    unsafe extern "system" fn tr_alloc(p: *mut CuDevicePtr, sz: usize) -> CuResult {
        let addr = NEXT_PTR.fetch_add((sz as u64).max(256), Ordering::Relaxed);
        events().lock().unwrap().push(format!("alloc:{sz}"));
        // SAFETY: Valid output slot.
        unsafe { *p = addr };
        CUDA_SUCCESS
    }
    unsafe extern "system" fn tr_free(p: CuDevicePtr) -> CuResult {
        events().lock().unwrap().push(format!("free:{p:#x}"));
        CUDA_SUCCESS
    }
    unsafe extern "system" fn cb_create(h: *mut CublasHandle) -> CublasStatus {
        // SAFETY: Valid output slot.
        unsafe { *h = 0x1110usize as CublasHandle };
        CUBLAS_STATUS_SUCCESS
    }
    unsafe extern "system" fn cb_destroy(_: CublasHandle) -> CublasStatus {
        events().lock().unwrap().push("cublas_destroy".into());
        CUBLAS_STATUS_SUCCESS
    }
    unsafe extern "system" fn cb_set_ws(
        _: CublasHandle,
        _: *mut c_void,
        bytes: usize,
    ) -> CublasStatus {
        WS_BYTES_SEEN.store(bytes, Ordering::Relaxed);
        events().lock().unwrap().push(format!("set_ws:{bytes}"));
        CUBLAS_STATUS_SUCCESS
    }
    unsafe extern "system" fn cb_sgemm(
        _: CublasHandle,
        _: CublasOperation,
        _: CublasOperation,
        _: c_int,
        _: c_int,
        _: c_int,
        _: *const f32,
        _: *const f32,
        _: c_int,
        _: *const f32,
        _: c_int,
        _: *const f32,
        _: *mut f32,
        _: c_int,
    ) -> CublasStatus {
        CUBLAS_STATUS_SUCCESS
    }
    unsafe extern "system" fn lt_create(h: *mut CublasLtHandle) -> CublasStatus {
        // SAFETY: Valid output slot.
        unsafe { *h = 0x2220usize as CublasLtHandle };
        CUBLAS_STATUS_SUCCESS
    }
    unsafe extern "system" fn lt_destroy(_: CublasLtHandle) -> CublasStatus {
        events().lock().unwrap().push("lt_destroy".into());
        CUBLAS_STATUS_SUCCESS
    }
    unsafe extern "system" fn lt_dc(
        _: *mut CublasLtMatmulDesc,
        _: c_int,
        _: c_int,
    ) -> CublasStatus {
        CUBLAS_STATUS_SUCCESS
    }
    unsafe extern "system" fn lt_dd(_: CublasLtMatmulDesc) -> CublasStatus {
        CUBLAS_STATUS_SUCCESS
    }
    unsafe extern "system" fn lt_ds(
        _: CublasLtMatmulDesc,
        _: c_int,
        _: *const c_void,
        _: usize,
    ) -> CublasStatus {
        CUBLAS_STATUS_SUCCESS
    }
    unsafe extern "system" fn lt_lc(
        _: *mut CublasLtMatrixLayout,
        _: c_int,
        _: u64,
        _: u64,
        _: i64,
    ) -> CublasStatus {
        CUBLAS_STATUS_SUCCESS
    }
    unsafe extern "system" fn lt_pc(_: *mut CublasLtMatmulPreference) -> CublasStatus {
        CUBLAS_STATUS_SUCCESS
    }
    unsafe extern "system" fn lt_he(
        _: CublasLtHandle,
        _: CublasLtMatmulDesc,
        _: CublasLtMatrixLayout,
        _: CublasLtMatrixLayout,
        _: CublasLtMatrixLayout,
        _: CublasLtMatrixLayout,
        _: CublasLtMatmulPreference,
        _: c_int,
        _: *mut CublasLtMatmulHeuristicResult,
        _: *mut c_int,
    ) -> CublasStatus {
        CUBLAS_STATUS_SUCCESS
    }
    unsafe extern "system" fn lt_mm(
        _: CublasLtHandle,
        _: CublasLtMatmulDesc,
        _: *const c_void,
        _: *const c_void,
        _: CublasLtMatrixLayout,
        _: *const c_void,
        _: CublasLtMatrixLayout,
        _: *const c_void,
        _: *const c_void,
        _: CublasLtMatrixLayout,
        _: *mut c_void,
        _: CublasLtMatrixLayout,
        _: *const CublasLtMatmulAlgo,
        _: *mut c_void,
        _: usize,
        _: CuStream,
    ) -> CublasStatus {
        CUBLAS_STATUS_SUCCESS
    }

    struct EnvGuard(Option<String>);
    impl Drop for EnvGuard {
        fn drop(&mut self) {
            match &self.0 {
                Some(v) => std::env::set_var("FIRE_CUDA_CUBLAS_WORKSPACE_MIB", v),
                None => std::env::remove_var("FIRE_CUDA_CUBLAS_WORKSPACE_MIB"),
            }
        }
    }

    let _lock = WS_ENV_LOCK.get_or_init(|| Mutex::new(())).lock().unwrap();
    let _env = EnvGuard(std::env::var("FIRE_CUDA_CUBLAS_WORKSPACE_MIB").ok());
    std::env::set_var("FIRE_CUDA_CUBLAS_WORKSPACE_MIB", "4");
    events().lock().unwrap().clear();
    WS_BYTES_SEEN.store(0, Ordering::Relaxed);

    let mut d_syms = mock_syms_1024();
    d_syms.cu_mem_alloc = tr_alloc;
    d_syms.cu_mem_free = tr_free;
    let driver = Arc::new(LoadedCudaDriver::from_symbols(d_syms));
    let cublas = LoadedCublas::from_symbols_with_lt(
        CublasSymbols {
            cublas_create: cb_create,
            cublas_destroy: cb_destroy,
            cublas_set_stream: None,
            cublas_set_workspace: Some(cb_set_ws),
            cublas_sgemm: cb_sgemm,
            cublas_sgemm_strided_batched: None,
            cublas_gemm_ex: None,
            cublas_gemm_strided_batched_ex: None,
        },
        CublasLtSymbols {
            cublas_lt_create: lt_create,
            cublas_lt_destroy: lt_destroy,
            cublas_lt_matmul_desc_create: lt_dc,
            cublas_lt_matmul_desc_destroy: lt_dd,
            cublas_lt_matmul_desc_set_attribute: lt_ds,
            cublas_lt_matrix_layout_create: lt_lc,
            cublas_lt_matrix_layout_destroy: lt_dd,
            cublas_lt_matmul_preference_create: lt_pc,
            cublas_lt_matmul_preference_destroy: lt_dd,
            cublas_lt_matmul_preference_set_attribute: lt_ds,
            cublas_lt_matmul_algo_get_heuristic: lt_he,
            cublas_lt_matmul: lt_mm,
        },
    );

    {
        let ctx = CudaContext::from_parts(867, driver, None, Some(cublas), None)?;
        assert_eq!(WS_BYTES_SEEN.load(Ordering::Relaxed), 4 * MIB);
        drop(ctx);
    }

    let evs = events().lock().unwrap().clone();
    let lt_pos = evs
        .iter()
        .position(|e| e == "lt_destroy")
        .expect("lt_destroy");
    let cb_pos = evs
        .iter()
        .position(|e| e == "cublas_destroy")
        .expect("cublas_destroy");
    let first_free = evs
        .iter()
        .position(|e| e.starts_with("free:"))
        .expect("cuMemFree");
    assert!(
        lt_pos < cb_pos && cb_pos < first_free,
        "bad teardown order: {evs:?}"
    );
    assert_eq!(evs.iter().filter(|e| e.starts_with("free:")).count(), 2);
    Ok(())
}

#[test]
fn mock_cuda_muon_fast_end_to_end_and_scaled_mm_fallback_parity() -> FireResult<()> {
    let ctx = new_mock_cuda_context(868)?;
    let coeffs: [[f32; 3]; 2] = [[3.4445, -4.7750, 2.0315], [3.4445, -4.7750, 2.0315]];

    for &(rows, cols, chunk, tc_level) in &[(32usize, 64usize, 1usize, 0u8), (64, 32, 2, 2)] {
        let mat = rows * cols;
        let w0 = det_vals(mat, 3, 0.1);
        let g0 = det_vals(mat, 11, 0.2);
        let mut weights = ctx.alloc_from_bytes(&encode_floats(&w0, DType::F32))?;
        let mut mom = ctx.alloc_zeroed(mat * 4)?;
        let mut var =
            ctx.alloc_from_bytes(&encode_floats(&vec![1.0f32; rows.max(cols)], DType::F32))?;
        let grad = ctx.alloc_from_bytes(&encode_floats(&g0, DType::F32))?;
        let work_elems = required_muon_work_f32_elems(1, rows, cols, chunk, false, tc_level)?;
        let mut work = ctx.alloc_zeroed(work_elems * 4)?;

        let mut p = CudaMuonStepParams {
            weights: &mut weights,
            mom: &mut mom,
            var: &mut var,
            work: &mut work,
            grads: &[(&grad, 0)],
            start_idx: 0,
            rows,
            cols,
            mu: 0.95,
            beta: 0.95,
            lr: 0.02,
            wd: 0.01,
            coeffs: &coeffs,
            steps: 2,
            chunk,
            compact: false,
            tc_level,
            grad_scale: 1.0,
        };
        assert!(ctx.launch_muon_f32_step(&mut p)? > 0);
        let w_after = decode_floats(&weights, DType::F32);
        let v_after = decode_floats(&var, DType::F32);
        assert!(w_after.iter().all(|v| v.is_finite()));
        assert!(v_after.iter().all(|v| v.is_finite() && *v > 0.0));
        assert!(w_after.iter().zip(&w0).any(|(a, b)| (a - b).abs() > 1e-4));
    }

    let a0 = TestTensor::zeros(&ctx, &[2, 0], DType::F8E4M3Fn)?;
    let b0 = TestTensor::zeros(&ctx, &[0, 3], DType::F8E4M3Fn)?;
    let bias = TestTensor::floats(&ctx, &[3], &[1.0, -2.0, 3.5], DType::F32)?;
    let out_k0 = ctx.run_scaled_mm(
        a0.view(),
        b0.view(),
        1.0,
        1.0,
        Some(bias.view()),
        DType::F32,
        false,
    )?;
    assert_close(
        "scaled_mm k=0",
        &decode_floats(&out_k0, DType::F32),
        &[1.0, -2.0, 3.5, 1.0, -2.0, 3.5],
        1e-6,
    );

    let out_inf = ctx.run_scaled_mm(
        a0.view(),
        b0.view(),
        f32::INFINITY,
        1.0,
        None,
        DType::F32,
        false,
    )?;
    assert!(decode_floats(&out_inf, DType::F32)
        .iter()
        .all(|v| v.is_nan()));
    assert!(matches!(
        ctx.run_fp8_quantize(bias.view(), DType::F8E4M3Fn, true),
        Err(FireError::ShapeMismatch(_))
    ));
    Ok(())
}

#[test]
fn muon_bf16_arch_mismatch_recovers_in_place_to_fp16_and_latches() -> FireResult<()> {
    use super::super::muon_fast::use_bf16_tc;
    use crate::cuda::driver::{CUDA_R_16BF, CUDA_R_16F};

    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    static NEXT_VA: AtomicU64 = AtomicU64::new(0x7_0000_0000);
    static NEXT_FN: AtomicUsize = AtomicUsize::new(0x7100);
    static FN_MAP: OnceLock<Mutex<HashMap<usize, String>>> = OnceLock::new();
    static NESTEROV_CALLS: AtomicUsize = AtomicUsize::new(0);
    static PACK16_BF16_ARGS: OnceLock<Mutex<Vec<i32>>> = OnceLock::new();
    static BF16_REJECTS: AtomicUsize = AtomicUsize::new(0);
    static FP16_OK: AtomicUsize = AtomicUsize::new(0);

    fn fn_map() -> &'static Mutex<HashMap<usize, String>> {
        FN_MAP.get_or_init(|| Mutex::new(HashMap::new()))
    }
    fn pack16_args() -> &'static Mutex<Vec<i32>> {
        PACK16_BF16_ARGS.get_or_init(|| Mutex::new(Vec::new()))
    }

    unsafe extern "system" fn m_alloc(p: *mut CuDevicePtr, sz: usize) -> CuResult {
        let span = (sz as u64)
            .checked_next_multiple_of(256)
            .unwrap_or(256)
            .max(256);
        // SAFETY: Valid output slot.
        unsafe { *p = NEXT_VA.fetch_add(span, Ordering::Relaxed) };
        CUDA_SUCCESS
    }
    unsafe extern "system" fn m_free(_: CuDevicePtr) -> CuResult {
        CUDA_SUCCESS
    }
    unsafe extern "system" fn m_get_fn(
        hf: *mut CuFunction,
        _: CuModule,
        name: *const c_char,
    ) -> CuResult {
        // SAFETY: Valid C string.
        let k = unsafe { CStr::from_ptr(name) }
            .to_string_lossy()
            .into_owned();
        let id = NEXT_FN.fetch_add(16, Ordering::Relaxed);
        fn_map().lock().unwrap().insert(id, k);
        // SAFETY: Valid output slot.
        unsafe { *hf = id as CuFunction };
        CUDA_SUCCESS
    }
    unsafe extern "system" fn m_launch(
        f: CuFunction,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: CuStream,
        params: *mut *mut c_void,
        _: *mut *mut c_void,
    ) -> CuResult {
        let name = fn_map()
            .lock()
            .unwrap()
            .get(&(f as usize))
            .cloned()
            .unwrap_or_default();
        if name == "fire_cuda_muon_nesterov" {
            NESTEROV_CALLS.fetch_add(1, Ordering::Relaxed);
        } else if name == "fire_cuda_muon_pack_16" && !params.is_null() {
            // SAFETY: `fire_cuda_muon_pack_16` arg[3] is `int is_bf16`.
            let slot = unsafe { *params.add(3) };
            if !slot.is_null() {
                // SAFETY: Non-null param slot points to stack `i32` argument.
                let is_bf16 = unsafe { ptr::read_unaligned(slot.cast::<i32>()) };
                pack16_args().lock().unwrap().push(is_bf16);
            }
        }
        CUDA_SUCCESS
    }
    unsafe extern "C" fn n_create(
        p: *mut NvrtcProgram,
        _: *const c_char,
        _: *const c_char,
        _: c_int,
        _: *const *const c_char,
        _: *const *const c_char,
    ) -> NvrtcResult {
        // SAFETY: Valid output slot.
        unsafe { *p = 0x79usize as NvrtcProgram };
        NVRTC_SUCCESS
    }
    unsafe extern "C" fn n_ok(_: NvrtcProgram, _: c_int, _: *const *const c_char) -> NvrtcResult {
        NVRTC_SUCCESS
    }
    unsafe extern "C" fn n_sz(_: NvrtcProgram, sz: *mut usize) -> NvrtcResult {
        // SAFETY: Valid output slot.
        unsafe { *sz = 12 };
        NVRTC_SUCCESS
    }
    unsafe extern "C" fn n_ptx(_: NvrtcProgram, buf: *mut c_char) -> NvrtcResult {
        let ptx = b".version 8\n\0";
        // SAFETY: Caller allocated 12 bytes.
        unsafe { ptr::copy_nonoverlapping(ptx.as_ptr(), buf.cast::<u8>(), ptx.len()) };
        NVRTC_SUCCESS
    }
    unsafe extern "C" fn n_lsz(_: NvrtcProgram, sz: *mut usize) -> NvrtcResult {
        // SAFETY: Valid output slot.
        unsafe { *sz = 0 };
        NVRTC_SUCCESS
    }
    unsafe extern "C" fn n_log(_: NvrtcProgram, _: *mut c_char) -> NvrtcResult {
        NVRTC_SUCCESS
    }
    unsafe extern "C" fn n_destroy(p: *mut NvrtcProgram) -> NvrtcResult {
        // SAFETY: Valid output slot.
        unsafe { *p = ptr::null_mut() };
        NVRTC_SUCCESS
    }
    unsafe extern "system" fn cb_create(h: *mut CublasHandle) -> CublasStatus {
        // SAFETY: Valid output slot.
        unsafe { *h = 0x7770usize as CublasHandle };
        CUBLAS_STATUS_SUCCESS
    }
    unsafe extern "system" fn cb_destroy(_: CublasHandle) -> CublasStatus {
        CUBLAS_STATUS_SUCCESS
    }
    unsafe extern "system" fn cb_set_stream(_: CublasHandle, _: CuStream) -> CublasStatus {
        CUBLAS_STATUS_SUCCESS
    }
    unsafe extern "system" fn cb_sgemm(
        _: CublasHandle,
        _: CublasOperation,
        _: CublasOperation,
        _: c_int,
        _: c_int,
        _: c_int,
        _: *const f32,
        _: *const f32,
        _: c_int,
        _: *const f32,
        _: c_int,
        _: *const f32,
        _: *mut f32,
        _: c_int,
    ) -> CublasStatus {
        CUBLAS_STATUS_SUCCESS
    }
    unsafe extern "system" fn cb_gemm_sb_ex(
        _: CublasHandle,
        _: c_int,
        _: c_int,
        _: c_int,
        _: c_int,
        _: c_int,
        _: *const c_void,
        _: *const c_void,
        a_type: c_int,
        _: c_int,
        _: i64,
        _: *const c_void,
        _: c_int,
        _: c_int,
        _: i64,
        _: *const c_void,
        _: *mut c_void,
        _: c_int,
        _: c_int,
        _: i64,
        _: c_int,
        _: c_int,
        _: c_int,
    ) -> CublasStatus {
        if a_type == CUDA_R_16BF {
            BF16_REJECTS.fetch_add(1, Ordering::Relaxed);
            return 8; // CUBLAS_STATUS_ARCH_MISMATCH
        }
        if a_type == CUDA_R_16F {
            FP16_OK.fetch_add(1, Ordering::Relaxed);
            return CUBLAS_STATUS_SUCCESS;
        }
        15
    }

    let _ser = LOCK.get_or_init(|| Mutex::new(())).lock().unwrap();
    NESTEROV_CALLS.store(0, Ordering::Relaxed);
    BF16_REJECTS.store(0, Ordering::Relaxed);
    FP16_OK.store(0, Ordering::Relaxed);
    pack16_args().lock().unwrap().clear();

    let ord = 869usize;
    struct PropsGuard(usize);
    impl Drop for PropsGuard {
        fn drop(&mut self) {
            let _ = remove_mock_device_properties(self.0);
        }
    }
    install_mock_device_properties(CudaDeviceProperties::new(
        ord,
        "Mock A100 BF16 Reject",
        8,
        0,
        24 * 1024 * 1024 * 1024,
        108,
        1024,
        32,
    ));
    let _pg = PropsGuard(ord);

    let mut d_syms = mock_syms_1024();
    d_syms.cu_mem_alloc = m_alloc;
    d_syms.cu_mem_free = m_free;
    d_syms.cu_module_get_function = m_get_fn;
    d_syms.cu_launch_kernel = m_launch;
    let driver = Arc::new(LoadedCudaDriver::from_symbols(d_syms));
    let nvrtc = NvrtcCompiler::from_symbols(NvrtcSymbols {
        nvrtc_create_program: n_create,
        nvrtc_compile_program: n_ok,
        nvrtc_get_ptx_size: n_sz,
        nvrtc_get_ptx: n_ptx,
        nvrtc_get_program_log_size: n_lsz,
        nvrtc_get_program_log: n_log,
        nvrtc_destroy_program: n_destroy,
    });
    let cublas = LoadedCublas::from_symbols(CublasSymbols {
        cublas_create: cb_create,
        cublas_destroy: cb_destroy,
        cublas_set_stream: Some(cb_set_stream),
        cublas_set_workspace: None,
        cublas_sgemm: cb_sgemm,
        cublas_sgemm_strided_batched: None,
        cublas_gemm_ex: None,
        cublas_gemm_strided_batched_ex: Some(cb_gemm_sb_ex),
    });
    let cache = std::env::temp_dir().join(format!("fire_muon_bf16_fb_{}", std::process::id()));
    let ctx = CudaContext::from_parts(ord, driver, Some(nvrtc), Some(cublas), Some(cache.clone()))?;
    assert!(use_bf16_tc(&ctx, true));

    let (rows, cols) = (32usize, 64usize);
    let mat = rows * cols;
    let coeffs: [[f32; 3]; 2] = [[3.4445, -4.7750, 2.0315], [3.4445, -4.7750, 2.0315]];
    let mut weights = ctx.alloc_uninit(mat * 4)?;
    let mut mom = ctx.alloc_uninit(mat * 4)?;
    let mut var = ctx.alloc_uninit(cols * 4)?;
    let grad = ctx.alloc_uninit(mat * 4)?;
    let work_elems = required_muon_work_f32_elems(1, rows, cols, 1, false, 2)?;
    let mut work = ctx.alloc_uninit(work_elems * 4)?;

    let mut params = CudaMuonStepParams {
        weights: &mut weights,
        mom: &mut mom,
        var: &mut var,
        work: &mut work,
        grads: &[(&grad, 0)],
        start_idx: 0,
        rows,
        cols,
        mu: 0.95,
        beta: 0.95,
        lr: 0.02,
        wd: 0.01,
        coeffs: &coeffs,
        steps: 2,
        chunk: 1,
        compact: false,
        tc_level: 2,
        grad_scale: 1.0,
    };
    assert!(ctx.launch_muon_f32_step(&mut params)? > 0);
    assert_eq!(NESTEROV_CALLS.load(Ordering::Relaxed), 1);
    assert!(BF16_REJECTS.load(Ordering::Relaxed) >= 1);
    assert!(FP16_OK.load(Ordering::Relaxed) >= 1);
    assert!(!use_bf16_tc(&ctx, true));
    let p_args = pack16_args().lock().unwrap().clone();
    assert!(!p_args.is_empty() && p_args.iter().all(|&v| v == 0));

    // Subsequent step must latch straight onto FP16 with zero BF16 attempts.
    let rejects_after_first = BF16_REJECTS.load(Ordering::Relaxed);
    assert!(ctx.launch_muon_f32_step(&mut params)? > 0);
    assert_eq!(BF16_REJECTS.load(Ordering::Relaxed), rejects_after_first);
    drop(ctx);
    let _ = std::fs::remove_dir_all(&cache);
    Ok(())
}

#[test]
fn cublas_state_stream_switch_reattaches_workspace_and_binds_ctx_on_drop() -> FireResult<()> {
    use crate::cuda::async_rt::{set_current_cuda_stream, CudaStream};
    use crate::cuda::pool::mock_vram::{mock_async_symbols, MOCK_ASYNC_TEST_LOCK};

    static EVENTS: OnceLock<Mutex<Vec<String>>> = OnceLock::new();
    static FAIL_RUNTIME_WS: AtomicUsize = AtomicUsize::new(0);
    static NEXT_PTR: AtomicU64 = AtomicU64::new(0x8_0000_0000);

    fn events() -> &'static Mutex<Vec<String>> {
        EVENTS.get_or_init(|| Mutex::new(Vec::new()))
    }

    unsafe extern "system" fn tr_bind(_: crate::cuda::driver::CuContext) -> CuResult {
        events().lock().unwrap().push("bind_ctx".into());
        CUDA_SUCCESS
    }
    unsafe extern "system" fn tr_alloc(p: *mut CuDevicePtr, sz: usize) -> CuResult {
        let addr = NEXT_PTR.fetch_add((sz as u64).max(256), Ordering::Relaxed);
        // SAFETY: Valid output slot.
        unsafe { *p = addr };
        CUDA_SUCCESS
    }
    unsafe extern "system" fn tr_free(p: CuDevicePtr) -> CuResult {
        events().lock().unwrap().push(format!("free:{p:#x}"));
        CUDA_SUCCESS
    }
    unsafe extern "system" fn cb_create(h: *mut CublasHandle) -> CublasStatus {
        // SAFETY: Valid output slot.
        unsafe { *h = 0x8100usize as CublasHandle };
        CUBLAS_STATUS_SUCCESS
    }
    unsafe extern "system" fn cb_destroy(_: CublasHandle) -> CublasStatus {
        events().lock().unwrap().push("cublas_destroy".into());
        CUBLAS_STATUS_SUCCESS
    }
    unsafe extern "system" fn cb_set_stream(_: CublasHandle, st: CuStream) -> CublasStatus {
        events()
            .lock()
            .unwrap()
            .push(format!("set_stream:{:#x}", st as usize));
        CUBLAS_STATUS_SUCCESS
    }
    unsafe extern "system" fn cb_set_ws(
        _: CublasHandle,
        _: *mut c_void,
        bytes: usize,
    ) -> CublasStatus {
        events().lock().unwrap().push(format!("set_ws:{bytes}"));
        if FAIL_RUNTIME_WS.load(Ordering::Relaxed) != 0 {
            15
        } else {
            CUBLAS_STATUS_SUCCESS
        }
    }
    unsafe extern "system" fn cb_sgemm(
        _: CublasHandle,
        _: CublasOperation,
        _: CublasOperation,
        _: c_int,
        _: c_int,
        _: c_int,
        _: *const f32,
        _: *const f32,
        _: c_int,
        _: *const f32,
        _: c_int,
        _: *const f32,
        _: *mut f32,
        _: c_int,
    ) -> CublasStatus {
        CUBLAS_STATUS_SUCCESS
    }

    struct EnvGuard(Option<String>);
    impl Drop for EnvGuard {
        fn drop(&mut self) {
            match &self.0 {
                Some(v) => std::env::set_var("FIRE_CUDA_CUBLAS_WORKSPACE_MIB", v),
                None => std::env::remove_var("FIRE_CUDA_CUBLAS_WORKSPACE_MIB"),
            }
        }
    }

    let _tlock = MOCK_ASYNC_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let _elock = WS_ENV_LOCK.get_or_init(|| Mutex::new(())).lock().unwrap();
    let _env = EnvGuard(std::env::var("FIRE_CUDA_CUBLAS_WORKSPACE_MIB").ok());
    std::env::set_var("FIRE_CUDA_CUBLAS_WORKSPACE_MIB", "2");
    FAIL_RUNTIME_WS.store(0, Ordering::Relaxed);
    events().lock().unwrap().clear();

    let mut d_syms = mock_syms_1024();
    d_syms.cu_ctx_set_current = tr_bind;
    d_syms.cu_mem_alloc = tr_alloc;
    d_syms.cu_mem_free = tr_free;
    let drv = Arc::new(LoadedCudaDriver::from_symbols_with_async(
        d_syms,
        mock_async_symbols(),
    ));
    let cublas = LoadedCublas::from_symbols(CublasSymbols {
        cublas_create: cb_create,
        cublas_destroy: cb_destroy,
        cublas_set_stream: Some(cb_set_stream),
        cublas_set_workspace: Some(cb_set_ws),
        cublas_sgemm: cb_sgemm,
        cublas_sgemm_strided_batched: None,
        cublas_gemm_ex: None,
        cublas_gemm_strided_batched_ex: None,
    });

    let ord = 871usize;
    let ctx = CudaContext::from_parts(ord, Arc::clone(&drv), None, Some(cublas), None)?;
    // Init must bind default stream BEFORE initial `cublasSetWorkspace`.
    {
        let evs = events().lock().unwrap();
        let ss = evs
            .iter()
            .position(|e| e.starts_with("set_stream:"))
            .expect("init set_stream");
        let ws = evs
            .iter()
            .position(|e| e.starts_with("set_ws:"))
            .expect("init set_ws");
        assert!(ss < ws, "init set_stream must precede set_ws: {evs:?}");
    }

    let a = ctx.alloc_uninit(16)?;
    let b = ctx.alloc_uninit(16)?;
    let mut c = ctx.alloc_uninit(16)?;

    // Switch to custom stream with failing runtime `set_ws`: must re-attempt `set_ws` and NOT free!
    let custom = CudaStream::new_with_driver(ord, 0, Arc::clone(&drv))?;
    let prev = set_current_cuda_stream(custom);
    FAIL_RUNTIME_WS.store(1, Ordering::Relaxed);
    events().lock().unwrap().clear();
    ctx.cublas_sgemm_row_major(&a, &b, &mut c, 2, 2, 2, 1.0, 0.0)?;
    {
        let evs = events().lock().unwrap();
        assert!(evs.iter().any(|e| e.starts_with("set_stream:")));
        assert!(evs.iter().any(|e| e.starts_with("set_ws:")));
        assert!(
            !evs.iter().any(|e| e.starts_with("free:")),
            "runtime re-attach failure must not cuMemFree workspace: {evs:?}"
        );
    }
    let _ = set_current_cuda_stream(prev);
    drop((a, b, c));

    // Drop must bind_ctx before cublas_destroy AND bind_ctx again before freeing workspace.
    events().lock().unwrap().clear();
    drop(ctx);
    let drop_evs = events().lock().unwrap().clone();
    let cb_pos = drop_evs
        .iter()
        .position(|e| e == "cublas_destroy")
        .expect("cublas_destroy");
    let free_pos = drop_evs
        .iter()
        .position(|e| e.starts_with("free:"))
        .expect("workspace free");
    assert!(drop_evs[..cb_pos].iter().any(|e| e == "bind_ctx"));
    assert!(drop_evs[cb_pos + 1..free_pos]
        .iter()
        .any(|e| e == "bind_ctx"));
    Ok(())
}
