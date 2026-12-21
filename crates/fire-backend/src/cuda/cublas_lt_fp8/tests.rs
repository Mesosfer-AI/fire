use std::ffi::{c_int, c_void};
use std::mem::size_of;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use fire_types::{DType, FireResult, Shape, Strides};

use super::plan_cache_exec::{bias_epilogue_dtype, is_cublas_lt_fp8_eligible, ScaleSource};
use crate::cuda::driver::{
    CuStream, CublasLtHandle, CublasLtMatmulDesc, CublasLtMatmulHeuristicResult,
    CublasLtMatmulPreference, CublasLtMatrixLayout, CublasLtSymbols, CublasStatus,
    CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, CUBLASLT_MATMUL_DESC_BIAS_POINTER,
    CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, CUBLAS_STATUS_SUCCESS, CUDA_R_16BF, CUDA_R_16F,
    CUDA_R_32F, CUDA_R_8F_E4M3,
};
use crate::cuda::CudaContext;
use crate::{StorageBuffer, TensorView};

#[test]
fn lt_fp8_eligibility_checks_cc_dims_dtypes_and_tn_alignment() {
    let (e4, e5) = (DType::F8E4M3Fn, DType::F8E5M2);
    let ok = |cc, d: [usize; 3], dt: [DType; 2], p: [u64; 2], s: [[usize; 2]; 2]| {
        is_cublas_lt_fp8_eligible(cc, d[0], d[1], d[2], dt[0], dt[1], p[0], &s[0], p[1], &s[1])
    };
    let (p, sq) = ([0x1000, 0x2000], [[16, 1], [1, 16]]);
    assert!(ok((8, 9), [16, 32, 48], [e4, e4], p, [[48, 1], [1, 48]]));
    assert!(ok((9, 0), [16, 16, 16], [e4, e5], p, sq));
    assert!(ok((8, 9), [16, 16, 16], [e5, e4], p, [[32, 1], [1, 32]]));
    assert!(!ok((7, 5), [16, 16, 16], [e4, e4], p, sq));
    assert!(!ok((8, 6), [16, 16, 16], [e4, e4], p, sq));
    assert!(!ok((8, 9), [16, 16, 16], [e5, e5], p, sq));
    assert!(!ok((8, 9), [15, 16, 16], [e4, e4], p, sq));
    assert!(!ok((8, 9), [16, 16, 16], [e4, e4], p, [[16, 1], [16, 1]]));
    assert!(!ok((8, 9), [16, 16, 16], [e4, e4], [0x1008, 0x2000], sq));
    assert!(!ok((8, 9), [16, 16, 16], [e4, e4], p, [[20, 1], [1, 16]]));
}

#[test]
fn bias_epilogue_eligibility_checks_dtype_contiguity_and_alignment() {
    let sb = StorageBuffer::Meta { byte_len: 128 };
    let sh = Shape::new(&[16]);
    let contig = Strides::contiguous(&sh);
    let strided = Strides::new(&[2]);

    let v_f16 = TensorView {
        buf: &sb,
        shape: &sh,
        strides: &contig,
        offset: 0,
        dtype: DType::F16,
    };
    let v_bf16 = TensorView {
        dtype: DType::BF16,
        ..v_f16
    };
    let v_f32 = TensorView {
        dtype: DType::F32,
        ..v_f16
    };
    let v_strided = TensorView {
        strides: &strided,
        ..v_f16
    };

    assert_eq!(
        bias_epilogue_dtype(&v_f16, 0x1000, DType::F16),
        Some(CUDA_R_16F)
    );
    assert_eq!(
        bias_epilogue_dtype(&v_bf16, 0x1010, DType::BF16),
        Some(CUDA_R_16BF)
    );
    assert_eq!(bias_epilogue_dtype(&v_f16, 0x1000, DType::BF16), None);
    assert_eq!(bias_epilogue_dtype(&v_bf16, 0x1010, DType::F16), None);
    assert_eq!(bias_epilogue_dtype(&v_f16, 0x1000, DType::F32), None);
    assert_eq!(bias_epilogue_dtype(&v_bf16, 0x1010, DType::F32), None);
    assert_eq!(bias_epilogue_dtype(&v_f16, 0x1008, DType::F16), None);
    assert_eq!(bias_epilogue_dtype(&v_f32, 0x1000, DType::F32), None);
    assert_eq!(bias_epilogue_dtype(&v_strided, 0x1000, DType::F16), None);
}

#[test]
fn mock_cuda_scaled_mm_host_and_device_scales_match_cpu() {
    let ctx = crate::cuda::ops_dispatch::new_mock_cuda_context(96).expect("mock cuda ctx");
    let (m, k, n) = (4usize, 6usize, 5usize);

    let a_vals: Vec<u8> = (0..(m * k))
        .map(|i| DType::f32_to_f8e4m3fn_bits(((i % 7) as f32 - 3.0) * 0.5))
        .collect();
    // Store weight `[n, k]` row-major so transposed view `b [k, n]` is col-major `[1, k]`.
    let b_vals: Vec<u8> = (0..(n * k))
        .map(|i| DType::f32_to_f8e5m2_bits(((i % 5) as f32 - 2.0) * 0.5))
        .collect();
    let bias_f32: Vec<f32> = (0..n).map(|i| 0.25 * (i as f32 + 1.0)).collect();
    let mut bias_bytes = Vec::with_capacity(n * 4);
    for &v in &bias_f32 {
        bias_bytes.extend_from_slice(&v.to_le_bytes());
    }

    let a_sh = Shape::new(&[m, k]);
    let a_st = Strides::contiguous(&a_sh);
    let b_sh = Shape::new(&[k, n]);
    let b_st = Strides::new(&[1, k]);
    let bias_sh = Shape::new(&[n]);
    let bias_st = Strides::contiguous(&bias_sh);

    let a_cpu = StorageBuffer::Cpu(crate::cpu_pool().alloc_from_bytes(&a_vals).expect("a cpu"));
    let b_cpu = StorageBuffer::Cpu(crate::cpu_pool().alloc_from_bytes(&b_vals).expect("b cpu"));
    let bias_cpu = StorageBuffer::Cpu(
        crate::cpu_pool()
            .alloc_from_bytes(&bias_bytes)
            .expect("bias cpu"),
    );

    let a_cuda = StorageBuffer::Cuda(ctx.alloc_from_bytes(&a_vals).expect("a cuda"));
    let b_cuda = StorageBuffer::Cuda(ctx.alloc_from_bytes(&b_vals).expect("b cuda"));
    let bias_cuda = StorageBuffer::Cuda(ctx.alloc_from_bytes(&bias_bytes).expect("bias cuda"));

    let va_cpu = TensorView {
        buf: &a_cpu,
        shape: &a_sh,
        strides: &a_st,
        offset: 0,
        dtype: DType::F8E4M3Fn,
    };
    let vb_cpu = TensorView {
        buf: &b_cpu,
        shape: &b_sh,
        strides: &b_st,
        offset: 0,
        dtype: DType::F8E5M2,
    };
    let vbias_cpu = TensorView {
        buf: &bias_cpu,
        shape: &bias_sh,
        strides: &bias_st,
        offset: 0,
        dtype: DType::F32,
    };

    let va_cuda = TensorView {
        buf: &a_cuda,
        ..va_cpu
    };
    let vb_cuda = TensorView {
        buf: &b_cuda,
        ..vb_cpu
    };
    let vbias_cuda = TensorView {
        buf: &bias_cuda,
        ..vbias_cpu
    };

    let (sa, sb) = (0.5f32, 0.25f32);
    let expected = crate::cpu::fp8_gemm::run_scaled_mm(
        crate::cpu_pool(),
        va_cpu,
        vb_cpu,
        sa,
        sb,
        Some(vbias_cpu),
        DType::F32,
        false,
    )
    .expect("cpu scaled_mm");
    let exp_f32 = expected.as_f32_slice();

    // 1) Host scalar scales path (`run_scaled_mm`).
    let got_host = ctx
        .run_scaled_mm(va_cuda, vb_cuda, sa, sb, Some(vbias_cuda), DType::F32, true)
        .expect("cuda run_scaled_mm");
    let got_host_f32 = crate::cpu::bytes_to_f32_vec(&got_host.read_to_host_bytes().expect("d2h"))
        .expect("f32 vec");
    assert_eq!(got_host_f32.len(), exp_f32.len());
    for (idx, (&g, &e)) in got_host_f32.iter().zip(exp_f32.iter()).enumerate() {
        assert!(
            (g - e).abs() <= 1e-4,
            "host-scale mismatch at {idx}: got {g}, expected {e}"
        );
    }

    // 2) Device scalar scales path (`run_scaled_mm_device_scales`, zero DtoH sync).
    let sa_dev = StorageBuffer::Cuda(ctx.alloc_from_bytes(&sa.to_le_bytes()).expect("sa dev"));
    let sb_dev = StorageBuffer::Cuda(ctx.alloc_from_bytes(&sb.to_le_bytes()).expect("sb dev"));
    let sc_sh = Shape::scalar();
    let sc_st = Strides::contiguous(&sc_sh);
    let vsa = TensorView {
        buf: &sa_dev,
        shape: &sc_sh,
        strides: &sc_st,
        offset: 0,
        dtype: DType::F32,
    };
    let vsb = TensorView {
        buf: &sb_dev,
        shape: &sc_sh,
        strides: &sc_st,
        offset: 0,
        dtype: DType::F32,
    };
    let got_dev = ctx
        .run_scaled_mm_device_scales(
            va_cuda,
            vb_cuda,
            vsa,
            vsb,
            Some(vbias_cuda),
            DType::F32,
            false,
        )
        .expect("cuda run_scaled_mm_device_scales");
    let got_dev_f32 =
        crate::cpu::bytes_to_f32_vec(&got_dev.read_to_host_bytes().expect("d2h")).expect("f32 vec");
    for (idx, (&g, &e)) in got_dev_f32.iter().zip(exp_f32.iter()).enumerate() {
        assert!(
            (g - e).abs() <= 1e-4,
            "device-scale mismatch at {idx}: got {g}, expected {e}"
        );
    }

    // 3) BF16 and F16 output dtypes without bias.
    for &out_dt in &[DType::F16, DType::BF16] {
        let out_buf = ctx
            .run_scaled_mm(va_cuda, vb_cuda, sa, sb, None, out_dt, false)
            .expect("half/bf16 out");
        assert_eq!(out_buf.len(), m * n * out_dt.byte_size());
    }

    // 4) Empty M=0 returns 0-byte allocation cleanly.
    let empty_sh = Shape::new(&[0, k]);
    let empty_st = Strides::contiguous(&empty_sh);
    let empty_buf = StorageBuffer::Cuda(ctx.alloc_zeroed(0).expect("empty"));
    let v_empty = TensorView {
        buf: &empty_buf,
        shape: &empty_sh,
        strides: &empty_st,
        offset: 0,
        dtype: DType::F8E4M3Fn,
    };
    let empty_out = ctx
        .run_scaled_mm(v_empty, vb_cuda, sa, sb, None, DType::F32, false)
        .expect("m=0");
    assert_eq!(empty_out.len(), 0);

    // 5) K=0 with Inf device scale yields NaN (0.0 * Inf = NaN) with zero DtoH sync.
    let k0_a_sh = Shape::new(&[2, 0]);
    let k0_b_sh = Shape::new(&[0, 3]);
    let k0_a_st = Strides::contiguous(&k0_a_sh);
    let k0_b_st = Strides::contiguous(&k0_b_sh);
    let inf_dev = StorageBuffer::Cuda(
        ctx.alloc_from_bytes(&f32::INFINITY.to_le_bytes())
            .expect("inf dev"),
    );
    let v_inf = TensorView {
        buf: &inf_dev,
        shape: &sc_sh,
        strides: &sc_st,
        offset: 0,
        dtype: DType::F32,
    };
    let k0_out = ctx
        .run_scaled_mm_device_scales(
            TensorView {
                buf: &empty_buf,
                shape: &k0_a_sh,
                strides: &k0_a_st,
                offset: 0,
                dtype: DType::F8E4M3Fn,
            },
            TensorView {
                buf: &empty_buf,
                shape: &k0_b_sh,
                strides: &k0_b_st,
                offset: 0,
                dtype: DType::F8E4M3Fn,
            },
            v_inf,
            vsb,
            None,
            DType::F32,
            false,
        )
        .expect("k=0 device inf scale");
    let k0_f32 =
        crate::cpu::bytes_to_f32_vec(&k0_out.read_to_host_bytes().expect("d2h")).expect("f32");
    assert_eq!(k0_f32.len(), 6);
    assert!(k0_f32.iter().all(|v| v.is_nan()));
}

#[test]
fn cublas_lt_fp8_algo_cache_f32_c_layout_and_prealloc_gate() -> FireResult<()> {
    use crate::cuda::async_rt::{set_current_cuda_stream, CudaGraph, CudaStream};
    use crate::cuda::driver::{
        CuDevice, CuResult, CublasHandle, CublasLtMatmulAlgo, CublasOperation, CublasSymbols,
        LoadedCublas, LoadedCudaDriver, CUDA_SUCCESS,
    };
    use crate::cuda::pool::mock_vram::{
        mock_async_symbols, mock_runtime_symbols, MOCK_ASYNC_TEST_LOCK,
    };
    use crate::cuda::{
        install_mock_device_properties, remove_mock_device_properties, CudaDeviceProperties,
    };
    use std::sync::{Arc, Mutex, OnceLock};

    static HEURISTIC_CALLS: AtomicUsize = AtomicUsize::new(0);
    static MATMUL_CALLS: AtomicUsize = AtomicUsize::new(0);
    static LAST_C_NULL: AtomicUsize = AtomicUsize::new(0);
    static LAYOUT_CREATES: AtomicUsize = AtomicUsize::new(0);
    static LAYOUT_DESTROYS: AtomicUsize = AtomicUsize::new(0);
    static DESC_CREATES: AtomicUsize = AtomicUsize::new(0);
    static DESC_DESTROYS: AtomicUsize = AtomicUsize::new(0);
    static PREF_CREATES: AtomicUsize = AtomicUsize::new(0);
    static PREF_DESTROYS: AtomicUsize = AtomicUsize::new(0);
    static LT_DESTROYS: AtomicUsize = AtomicUsize::new(0);
    static DESTROY_AFTER_LT_DESTROY: AtomicUsize = AtomicUsize::new(0);
    static FAIL_BIAS_SET: AtomicBool = AtomicBool::new(false);
    static REJECT_C_F32: AtomicBool = AtomicBool::new(false);
    static LAYOUT_DTS: OnceLock<Mutex<Vec<c_int>>> = OnceLock::new();
    static DESC_PTR_ATTRS: OnceLock<Mutex<Vec<(c_int, u64)>>> = OnceLock::new();
    static NEXT_LAYOUT: AtomicUsize = AtomicUsize::new(0x3100);
    static NEXT_DESC: AtomicUsize = AtomicUsize::new(0x6300);

    fn layout_dts() -> &'static Mutex<Vec<c_int>> {
        LAYOUT_DTS.get_or_init(|| Mutex::new(Vec::new()))
    }
    fn desc_ptr_attrs() -> &'static Mutex<Vec<(c_int, u64)>> {
        DESC_PTR_ATTRS.get_or_init(|| Mutex::new(Vec::new()))
    }

    unsafe extern "system" fn count_1024(c: *mut c_int) -> CuResult {
        // SAFETY: Valid output slot.
        unsafe { *c = 1024 };
        CUDA_SUCCESS
    }
    unsafe extern "system" fn dev_1024(d: *mut CuDevice, o: c_int) -> CuResult {
        if !(0..1024).contains(&o) {
            return 101;
        }
        // SAFETY: Valid output slot.
        unsafe { *d = o };
        CUDA_SUCCESS
    }
    unsafe extern "system" fn cb_create(h: *mut CublasHandle) -> CublasStatus {
        // SAFETY: Valid output slot.
        unsafe { *h = 0x6100usize as CublasHandle };
        CUBLAS_STATUS_SUCCESS
    }
    unsafe extern "system" fn cb_destroy(_: CublasHandle) -> CublasStatus {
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
        unsafe { *h = 0x6200usize as CublasLtHandle };
        CUBLAS_STATUS_SUCCESS
    }
    unsafe extern "system" fn lt_destroy(_: CublasLtHandle) -> CublasStatus {
        LT_DESTROYS.fetch_add(1, Ordering::Relaxed);
        CUBLAS_STATUS_SUCCESS
    }
    unsafe extern "system" fn lt_dc(
        d: *mut CublasLtMatmulDesc,
        _: c_int,
        _: c_int,
    ) -> CublasStatus {
        DESC_CREATES.fetch_add(1, Ordering::Relaxed);
        let id = NEXT_DESC.fetch_add(16, Ordering::Relaxed);
        // SAFETY: Valid output slot.
        unsafe { *d = id as CublasLtMatmulDesc };
        CUBLAS_STATUS_SUCCESS
    }
    unsafe extern "system" fn lt_dd(_: CublasLtMatmulDesc) -> CublasStatus {
        if LT_DESTROYS.load(Ordering::Relaxed) > 0 {
            DESTROY_AFTER_LT_DESTROY.fetch_add(1, Ordering::Relaxed);
        }
        DESC_DESTROYS.fetch_add(1, Ordering::Relaxed);
        CUBLAS_STATUS_SUCCESS
    }
    unsafe extern "system" fn lt_ds(
        _: CublasLtMatmulDesc,
        attr: c_int,
        buf: *const c_void,
        sz: usize,
    ) -> CublasStatus {
        if attr == CUBLASLT_MATMUL_DESC_BIAS_POINTER && FAIL_BIAS_SET.load(Ordering::Relaxed) {
            return 1;
        }
        if matches!(
            attr,
            CUBLASLT_MATMUL_DESC_A_SCALE_POINTER
                | CUBLASLT_MATMUL_DESC_B_SCALE_POINTER
                | CUBLASLT_MATMUL_DESC_BIAS_POINTER
        ) && sz == size_of::<*const c_void>()
            && !buf.is_null()
        {
            // SAFETY: Caller passes a pointer to a `*const c_void` attribute value.
            let ptr_val =
                unsafe { ptr::read_unaligned(buf.cast::<*const c_void>()) } as usize as u64;
            desc_ptr_attrs().lock().unwrap().push((attr, ptr_val));
        }
        CUBLAS_STATUS_SUCCESS
    }
    unsafe extern "system" fn lt_lc(
        l: *mut CublasLtMatrixLayout,
        dt: c_int,
        _: u64,
        _: u64,
        _: i64,
    ) -> CublasStatus {
        LAYOUT_CREATES.fetch_add(1, Ordering::Relaxed);
        layout_dts().lock().unwrap().push(dt);
        let id = NEXT_LAYOUT.fetch_add(16, Ordering::Relaxed);
        // SAFETY: Valid output slot; encode `dt` in low 8 bits for heuristic inspection.
        unsafe { *l = ((id << 8) | (dt as usize & 0xFF)) as CublasLtMatrixLayout };
        CUBLAS_STATUS_SUCCESS
    }
    unsafe extern "system" fn lt_ld(_: CublasLtMatrixLayout) -> CublasStatus {
        if LT_DESTROYS.load(Ordering::Relaxed) > 0 {
            DESTROY_AFTER_LT_DESTROY.fetch_add(1, Ordering::Relaxed);
        }
        LAYOUT_DESTROYS.fetch_add(1, Ordering::Relaxed);
        CUBLAS_STATUS_SUCCESS
    }
    unsafe extern "system" fn lt_pc(p: *mut CublasLtMatmulPreference) -> CublasStatus {
        PREF_CREATES.fetch_add(1, Ordering::Relaxed);
        // SAFETY: Valid output slot.
        unsafe { *p = 0x6400usize as CublasLtMatmulPreference };
        CUBLAS_STATUS_SUCCESS
    }
    unsafe extern "system" fn lt_pd(_: CublasLtMatmulPreference) -> CublasStatus {
        PREF_DESTROYS.fetch_add(1, Ordering::Relaxed);
        CUBLAS_STATUS_SUCCESS
    }
    unsafe extern "system" fn lt_ps(
        _: CublasLtMatmulPreference,
        _: c_int,
        _: *const c_void,
        _: usize,
    ) -> CublasStatus {
        CUBLAS_STATUS_SUCCESS
    }
    unsafe extern "system" fn lt_he(
        _: CublasLtHandle,
        _: CublasLtMatmulDesc,
        _: CublasLtMatrixLayout,
        _: CublasLtMatrixLayout,
        lc: CublasLtMatrixLayout,
        _: CublasLtMatrixLayout,
        _: CublasLtMatmulPreference,
        _: c_int,
        res: *mut CublasLtMatmulHeuristicResult,
        ret: *mut c_int,
    ) -> CublasStatus {
        HEURISTIC_CALLS.fetch_add(1, Ordering::Relaxed);
        if ((lc as usize) & 0xFF) as c_int == CUDA_R_32F && REJECT_C_F32.load(Ordering::Relaxed) {
            // SAFETY: Valid output count slot.
            unsafe { *ret = 0 };
            return 15;
        }
        // SAFETY: Caller provides valid single-entry result and count slots.
        unsafe {
            (*res).algo = CublasLtMatmulAlgo { data: [42; 8] };
            (*res).workspace_size = 0;
            (*res).state = CUBLAS_STATUS_SUCCESS;
            *ret = 1;
        }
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
        c: *const c_void,
        _: CublasLtMatrixLayout,
        _: *mut c_void,
        _: CublasLtMatrixLayout,
        _: *const CublasLtMatmulAlgo,
        _: *mut c_void,
        _: usize,
        _: CuStream,
    ) -> CublasStatus {
        MATMUL_CALLS.fetch_add(1, Ordering::Relaxed);
        LAST_C_NULL.store(usize::from(c.is_null()), Ordering::Relaxed);
        CUBLAS_STATUS_SUCCESS
    }

    let _lock = MOCK_ASYNC_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    HEURISTIC_CALLS.store(0, Ordering::Relaxed);
    MATMUL_CALLS.store(0, Ordering::Relaxed);
    LAST_C_NULL.store(0, Ordering::Relaxed);
    LAYOUT_CREATES.store(0, Ordering::Relaxed);
    LAYOUT_DESTROYS.store(0, Ordering::Relaxed);
    DESC_CREATES.store(0, Ordering::Relaxed);
    DESC_DESTROYS.store(0, Ordering::Relaxed);
    PREF_CREATES.store(0, Ordering::Relaxed);
    PREF_DESTROYS.store(0, Ordering::Relaxed);
    LT_DESTROYS.store(0, Ordering::Relaxed);
    DESTROY_AFTER_LT_DESTROY.store(0, Ordering::Relaxed);
    FAIL_BIAS_SET.store(false, Ordering::Relaxed);
    REJECT_C_F32.store(false, Ordering::Relaxed);
    layout_dts().lock().unwrap().clear();
    desc_ptr_attrs().lock().unwrap().clear();

    let ord = 870usize;
    struct PropsGuard(usize);
    impl Drop for PropsGuard {
        fn drop(&mut self) {
            let _ = remove_mock_device_properties(self.0);
        }
    }
    install_mock_device_properties(CudaDeviceProperties::new(
        ord,
        "Mock L4 Ada",
        8,
        9,
        24 * 1024 * 1024 * 1024,
        58,
        1024,
        32,
    ));
    let _pg = PropsGuard(ord);

    let mut d_syms = mock_runtime_symbols();
    d_syms.cu_device_get_count = count_1024;
    d_syms.cu_device_get = dev_1024;
    let drv = Arc::new(LoadedCudaDriver::from_symbols_with_async(
        d_syms,
        mock_async_symbols(),
    ));
    let cublas = LoadedCublas::from_symbols_with_lt(
        CublasSymbols {
            cublas_create: cb_create,
            cublas_destroy: cb_destroy,
            cublas_set_stream: None,
            cublas_set_workspace: None,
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
            cublas_lt_matrix_layout_destroy: lt_ld,
            cublas_lt_matmul_preference_create: lt_pc,
            cublas_lt_matmul_preference_destroy: lt_pd,
            cublas_lt_matmul_preference_set_attribute: lt_ps,
            cublas_lt_matmul_algo_get_heuristic: lt_he,
            cublas_lt_matmul: lt_mm,
        },
    );
    let ctx = CudaContext::from_parts(ord, Arc::clone(&drv), None, Some(cublas), None)?;

    let a_buf = ctx.alloc_zeroed(16 * 16)?;
    let b_buf = ctx.alloc_zeroed(16 * 16)?;
    let a_sb = StorageBuffer::Cuda(a_buf);
    let b_sb = StorageBuffer::Cuda(b_buf);
    let sh = Shape::new(&[16, 16]);
    let a_st = Strides::contiguous(&sh);
    let b_st = Strides::new(&[1, 16]);
    let va = TensorView {
        buf: &a_sb,
        shape: &sh,
        strides: &a_st,
        offset: 0,
        dtype: DType::F8E4M3Fn,
    };
    let vb = TensorView {
        buf: &b_sb,
        shape: &sh,
        strides: &b_st,
        offset: 0,
        dtype: DType::F8E4M3Fn,
    };

    let sa1_buf = ctx.alloc_from_bytes(&1.0f32.to_le_bytes())?;
    let sb1_buf = ctx.alloc_from_bytes(&1.0f32.to_le_bytes())?;
    let sa2_buf = ctx.alloc_from_bytes(&0.5f32.to_le_bytes())?;
    let sb2_buf = ctx.alloc_from_bytes(&2.0f32.to_le_bytes())?;
    let (sa1_ptr, sb1_ptr) = (sa1_buf.device_ptr(), sb1_buf.device_ptr());
    let (sa2_ptr, sb2_ptr) = (sa2_buf.device_ptr(), sb2_buf.device_ptr());
    assert_ne!(sa1_ptr, sa2_ptr);
    assert_ne!(sb1_ptr, sb2_ptr);
    let (sa1_sb, sb1_sb) = (StorageBuffer::Cuda(sa1_buf), StorageBuffer::Cuda(sb1_buf));
    let (sa2_sb, sb2_sb) = (StorageBuffer::Cuda(sa2_buf), StorageBuffer::Cuda(sb2_buf));
    let sc_sh = Shape::scalar();
    let sc_st = Strides::contiguous(&sc_sh);
    fn mk_view<'a>(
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

    // First device-scale call: out_dtype=F32 prefers CUDA 13 native c_layout=F32, d_layout=F32,
    // C=out_ptr, and caches layouts + descriptor + heuristic algorithm.
    let _out1 = ctx.run_scaled_mm_device_scales(
        va,
        vb,
        mk_view(&sa1_sb, &sc_sh, &sc_st, DType::F32),
        mk_view(&sb1_sb, &sc_sh, &sc_st, DType::F32),
        None,
        DType::F32,
        true,
    )?;
    assert_eq!(LAYOUT_CREATES.load(Ordering::Relaxed), 4);
    assert_eq!(DESC_CREATES.load(Ordering::Relaxed), 1);
    assert_eq!(HEURISTIC_CALLS.load(Ordering::Relaxed), 1);
    assert_eq!(MATMUL_CALLS.load(Ordering::Relaxed), 1);
    assert_eq!(LAST_C_NULL.load(Ordering::Relaxed), 0);
    assert_eq!(
        layout_dts().lock().unwrap().as_slice(),
        &[CUDA_R_8F_E4M3, CUDA_R_8F_E4M3, CUDA_R_32F, CUDA_R_32F]
    );
    assert_eq!(
        desc_ptr_attrs().lock().unwrap().as_slice(),
        &[
            (CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, sb1_ptr),
            (CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, sa1_ptr),
        ]
    );

    // Second identical-shape call with different scale pointers hits the cached plan:
    // zero new layouts/descs/heuristics, updating only A_SCALE_POINTER and B_SCALE_POINTER.
    desc_ptr_attrs().lock().unwrap().clear();
    let _out2 = ctx.run_scaled_mm_device_scales(
        va,
        vb,
        mk_view(&sa2_sb, &sc_sh, &sc_st, DType::F32),
        mk_view(&sb2_sb, &sc_sh, &sc_st, DType::F32),
        None,
        DType::F32,
        true,
    )?;
    assert_eq!(LAYOUT_CREATES.load(Ordering::Relaxed), 4);
    assert_eq!(DESC_CREATES.load(Ordering::Relaxed), 1);
    assert_eq!(HEURISTIC_CALLS.load(Ordering::Relaxed), 1);
    assert_eq!(MATMUL_CALLS.load(Ordering::Relaxed), 2);
    assert_eq!(LAYOUT_DESTROYS.load(Ordering::Relaxed), 0);
    assert_eq!(DESC_DESTROYS.load(Ordering::Relaxed), 0);
    assert_eq!(
        desc_ptr_attrs().lock().unwrap().as_slice(),
        &[
            (CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, sb2_ptr),
            (CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, sa2_ptr),
        ]
    );

    // Host-scale call with matching shape reuses the same cached plain plan.
    let _out_host = ctx.run_scaled_mm(va, vb, 0.5, 2.0, None, DType::F32, true)?;
    assert_eq!(LAYOUT_CREATES.load(Ordering::Relaxed), 4);
    assert_eq!(DESC_CREATES.load(Ordering::Relaxed), 1);
    assert_eq!(HEURISTIC_CALLS.load(Ordering::Relaxed), 1);
    assert_eq!(MATMUL_CALLS.load(Ordering::Relaxed), 3);

    // Bias-epilogue plan cache updates A_SCALE_POINTER, B_SCALE_POINTER, and BIAS_POINTER.
    let bias1_buf = ctx.alloc_zeroed(16 * 2)?;
    let bias2_buf = ctx.alloc_zeroed(16 * 2)?;
    let (bias1_ptr, bias2_ptr) = (bias1_buf.device_ptr(), bias2_buf.device_ptr());
    assert_ne!(bias1_ptr, bias2_ptr);
    let (bias1_sb, bias2_sb) = (
        StorageBuffer::Cuda(bias1_buf),
        StorageBuffer::Cuda(bias2_buf),
    );
    let bias_sh = Shape::new(&[16]);
    let bias_st = Strides::contiguous(&bias_sh);
    let _out3 = ctx.run_scaled_mm_device_scales(
        va,
        vb,
        mk_view(&sa1_sb, &sc_sh, &sc_st, DType::F32),
        mk_view(&sb1_sb, &sc_sh, &sc_st, DType::F32),
        Some(mk_view(&bias1_sb, &bias_sh, &bias_st, DType::F16)),
        DType::F16,
        true,
    )?;
    assert_eq!(LAYOUT_CREATES.load(Ordering::Relaxed), 8);
    assert_eq!(DESC_CREATES.load(Ordering::Relaxed), 2);
    assert_eq!(HEURISTIC_CALLS.load(Ordering::Relaxed), 2);
    assert_eq!(MATMUL_CALLS.load(Ordering::Relaxed), 4);
    assert_eq!(LAST_C_NULL.load(Ordering::Relaxed), 0);

    desc_ptr_attrs().lock().unwrap().clear();
    let _out4 = ctx.run_scaled_mm_device_scales(
        va,
        vb,
        mk_view(&sa2_sb, &sc_sh, &sc_st, DType::F32),
        mk_view(&sb2_sb, &sc_sh, &sc_st, DType::F32),
        Some(mk_view(&bias2_sb, &bias_sh, &bias_st, DType::F16)),
        DType::F16,
        true,
    )?;
    assert_eq!(LAYOUT_CREATES.load(Ordering::Relaxed), 8);
    assert_eq!(DESC_CREATES.load(Ordering::Relaxed), 2);
    assert_eq!(HEURISTIC_CALLS.load(Ordering::Relaxed), 2);
    assert_eq!(MATMUL_CALLS.load(Ordering::Relaxed), 5);
    assert_eq!(
        desc_ptr_attrs().lock().unwrap().as_slice(),
        &[
            (CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, sb2_ptr),
            (CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, sa2_ptr),
            (CUBLASLT_MATMUL_DESC_BIAS_POINTER, bias2_ptr),
        ]
    );

    // Cached `key_bias` plan whose `BIAS_POINTER` update fails is evicted and falls through
    // cleanly to `key_plain` (`fused_bias == false`).
    let StorageBuffer::Cuda(ref a_raw) = a_sb else {
        unreachable!();
    };
    let StorageBuffer::Cuda(ref b_raw) = b_sb else {
        unreachable!();
    };
    let StorageBuffer::Cuda(ref sa2_raw) = sa2_sb else {
        unreachable!();
    };
    let StorageBuffer::Cuda(ref sb2_raw) = sb2_sb else {
        unreachable!();
    };
    let dev_scales2 = ScaleSource::Device {
        a_view: mk_view(&sa2_sb, &sc_sh, &sc_st, DType::F32),
        a_buf: sa2_raw,
        a_ptr: sa2_ptr,
        b_view: mk_view(&sb2_sb, &sc_sh, &sc_st, DType::F32),
        b_buf: sb2_raw,
        b_ptr: sb2_ptr,
    };
    FAIL_BIAS_SET.store(true, Ordering::Relaxed);
    let fallback_res = ctx.try_cublas_lt_fp8_matmul(
        va,
        a_raw,
        vb,
        b_raw,
        &dev_scales2,
        Some(mk_view(&bias2_sb, &bias_sh, &bias_st, DType::F16)),
        DType::F16,
        true,
        16,
        16,
        16,
        "test_bias_attr_err",
    );
    FAIL_BIAS_SET.store(false, Ordering::Relaxed);
    assert!(matches!(fallback_res?, Some((_, false))));
    assert_eq!(DESC_DESTROYS.load(Ordering::Relaxed), 1);
    assert_eq!(LAYOUT_DESTROYS.load(Ordering::Relaxed), 4);
    assert_eq!(HEURISTIC_CALLS.load(Ordering::Relaxed), 3);
    assert_eq!(MATMUL_CALLS.load(Ordering::Relaxed), 6);

    // Repeat with `kb` uncached and failing while `kp` is cached: Pass 2 reuses cached `kp`
    // with zero extra heuristics or cache evictions.
    FAIL_BIAS_SET.store(true, Ordering::Relaxed);
    let reuse_kp = ctx.try_cublas_lt_fp8_matmul(
        va,
        a_raw,
        vb,
        b_raw,
        &dev_scales2,
        Some(mk_view(&bias2_sb, &bias_sh, &bias_st, DType::F16)),
        DType::F16,
        true,
        16,
        16,
        16,
        "test_bias_reuse_kp",
    );
    FAIL_BIAS_SET.store(false, Ordering::Relaxed);
    assert!(matches!(reuse_kp?, Some((_, false))));
    assert_eq!(HEURISTIC_CALLS.load(Ordering::Relaxed), 3);
    assert_eq!(LAYOUT_DESTROYS.load(Ordering::Relaxed), 4);
    assert_eq!(MATMUL_CALLS.load(Ordering::Relaxed), 7);

    // CUDA 12.x fallback: when c_layout=F32 is rejected, fall through to c_layout=BF16 + C=NULL
    // and hit the cached C=BF16 plan on the next call without re-querying heuristics.
    layout_dts().lock().unwrap().clear();
    REJECT_C_F32.store(true, Ordering::Relaxed);
    let h_before = HEURISTIC_CALLS.load(Ordering::Relaxed);
    let _ = ctx.run_scaled_mm_device_scales(
        va,
        vb,
        mk_view(&sa1_sb, &sc_sh, &sc_st, DType::F32),
        mk_view(&sb1_sb, &sc_sh, &sc_st, DType::F32),
        None,
        DType::F32,
        false,
    )?;
    assert_eq!(LAST_C_NULL.load(Ordering::Relaxed), 1);
    assert_eq!(HEURISTIC_CALLS.load(Ordering::Relaxed), h_before + 2);
    let dts = layout_dts().lock().unwrap().clone();
    assert_eq!(
        dts[..4],
        [CUDA_R_8F_E4M3, CUDA_R_8F_E4M3, CUDA_R_32F, CUDA_R_32F]
    );
    assert_eq!(
        dts[4..],
        [CUDA_R_8F_E4M3, CUDA_R_8F_E4M3, CUDA_R_16BF, CUDA_R_32F]
    );
    let _out_c12_2 = ctx.run_scaled_mm_device_scales(
        va,
        vb,
        mk_view(&sa2_sb, &sc_sh, &sc_st, DType::F32),
        mk_view(&sb2_sb, &sc_sh, &sc_st, DType::F32),
        None,
        DType::F32,
        false,
    )?;
    assert_eq!(HEURISTIC_CALLS.load(Ordering::Relaxed), h_before + 2);
    assert_eq!(LAST_C_NULL.load(Ordering::Relaxed), 1);
    REJECT_C_F32.store(false, Ordering::Relaxed);

    // Graph capture + host scales short-circuits BEFORE allocating `out`.
    let prev = set_current_cuda_stream(CudaStream::default_for(ord));
    let graph = CudaGraph::new_with_driver(ord, Arc::clone(&drv));
    graph.capture_begin(None)?;
    let allocs_before = ctx.memory_stats().alloc_calls;
    let res = ctx.try_cublas_lt_fp8_matmul(
        va,
        a_raw,
        vb,
        b_raw,
        &ScaleSource::Host(1.0, 1.0),
        None,
        DType::F32,
        true,
        16,
        16,
        16,
        "test",
    )?;
    assert!(res.is_none());
    assert_eq!(ctx.memory_stats().alloc_calls, allocs_before);
    graph.capture_end()?;
    let _ = set_current_cuda_stream(prev);

    // Dropping `CudaContext` destroys all cached layouts and descriptors before `lt_destroy`.
    drop(ctx);
    assert_eq!(LT_DESTROYS.load(Ordering::Relaxed), 1);
    assert_eq!(
        LAYOUT_DESTROYS.load(Ordering::Relaxed),
        LAYOUT_CREATES.load(Ordering::Relaxed)
    );
    assert_eq!(
        DESC_DESTROYS.load(Ordering::Relaxed),
        DESC_CREATES.load(Ordering::Relaxed)
    );
    assert_eq!(
        PREF_DESTROYS.load(Ordering::Relaxed),
        PREF_CREATES.load(Ordering::Relaxed)
    );
    assert!(PREF_CREATES.load(Ordering::Relaxed) > 0);
    assert_eq!(DESTROY_AFTER_LT_DESTROY.load(Ordering::Relaxed), 0);
    Ok(())
}
