use super::*;
use crate::cuda::driver::{CuFunction, CuResult, CuStream, LoadedCudaDriver};
use crate::cuda::kernels_core_ext::{
    CudaBitwiseOp, CudaMaskedReduceOp, CudaReduceOp, CudaSpecialBinaryOp, CudaSpecialUnaryOp,
};
use crate::cuda::nvrtc::PtxCacheHit;
use crate::cuda::nvrtc::{NvrtcCompiler, NvrtcProgram, NvrtcResult, NvrtcSymbols, NVRTC_SUCCESS};
use crate::cuda::pool::mock_vram::mock_runtime_symbols;
use crate::{BinaryOp, UnaryOp};
use fire_types::DType;
use std::ffi::{c_char, c_int, c_uint};
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Debug, Clone, PartialEq, Eq)]
struct RecordedLaunch {
    grid: [u32; 3],
    block: [u32; 3],
    shared_mem: u32,
    first_arg_u64: u64,
    second_arg_u64: u64,
}

static TEST_SERIAL: Mutex<()> = Mutex::new(());
static LAUNCH_LOG: OnceLock<Mutex<Vec<RecordedLaunch>>> = OnceLock::new();
static SYNC_COUNTER: AtomicUsize = AtomicUsize::new(0);
static COMPILE_COUNTER: AtomicUsize = AtomicUsize::new(0);

fn launch_log() -> &'static Mutex<Vec<RecordedLaunch>> {
    LAUNCH_LOG.get_or_init(|| Mutex::new(Vec::new()))
}

unsafe extern "system" fn recording_launch(
    f: CuFunction,
    gx: c_uint,
    gy: c_uint,
    gz: c_uint,
    bx: c_uint,
    by: c_uint,
    bz: c_uint,
    sm: c_uint,
    st: CuStream,
    params: *mut *mut c_void,
    extra: *mut *mut c_void,
) -> CuResult {
    if f.is_null() || gx == 0 || gy == 0 || gz == 0 || bx == 0 || by == 0 || bz == 0 {
        return 1;
    }
    let (first, second) = if params.is_null() {
        (0u64, 0u64)
    } else {
        // SAFETY: Every launcher passes at least 2 valid leading `u64` device pointer slots.
        unsafe {
            let p0 = *params;
            let p1 = *params.add(1);
            let v0 = if p0.is_null() { 0 } else { *(p0.cast::<u64>()) };
            let v1 = if p1.is_null() { 0 } else { *(p1.cast::<u64>()) };
            (v0, v1)
        }
    };
    launch_log()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(RecordedLaunch {
            grid: [gx, gy, gz],
            block: [bx, by, bz],
            shared_mem: sm,
            first_arg_u64: first,
            second_arg_u64: second,
        });
    // SAFETY: Forwarding to baseline mock driver launch symbol.
    unsafe {
        (mock_runtime_symbols().cu_launch_kernel)(f, gx, gy, gz, bx, by, bz, sm, st, params, extra)
    }
}

unsafe extern "system" fn recording_sync(st: CuStream) -> CuResult {
    SYNC_COUNTER.fetch_add(1, Ordering::Relaxed);
    // SAFETY: Forwarding to baseline mock driver sync symbol.
    unsafe { (mock_runtime_symbols().cu_stream_synchronize)(st) }
}

unsafe extern "C" fn mock_nvrtc_create(
    prog: *mut NvrtcProgram,
    _src: *const c_char,
    _name: *const c_char,
    _nh: c_int,
    _h: *const *const c_char,
    _inc: *const *const c_char,
) -> NvrtcResult {
    // SAFETY: Caller passes valid output handle pointer.
    unsafe { *prog = 0x55usize as NvrtcProgram };
    NVRTC_SUCCESS
}

unsafe extern "C" fn mock_nvrtc_compile(
    _prog: NvrtcProgram,
    _n: c_int,
    _opts: *const *const c_char,
) -> NvrtcResult {
    COMPILE_COUNTER.fetch_add(1, Ordering::Relaxed);
    NVRTC_SUCCESS
}

unsafe extern "C" fn mock_nvrtc_ptx_size(_prog: NvrtcProgram, sz: *mut usize) -> NvrtcResult {
    // SAFETY: Caller passes valid output pointer.
    unsafe { *sz = 12 };
    NVRTC_SUCCESS
}

unsafe extern "C" fn mock_nvrtc_ptx(_prog: NvrtcProgram, buf: *mut c_char) -> NvrtcResult {
    let ptx = b".version 8\n\0";
    // SAFETY: Caller allocated 12 bytes matching `mock_nvrtc_ptx_size`.
    unsafe {
        ptr::copy_nonoverlapping(ptx.as_ptr(), buf.cast::<u8>(), ptx.len());
    }
    NVRTC_SUCCESS
}

unsafe extern "C" fn mock_nvrtc_log_size(_prog: NvrtcProgram, sz: *mut usize) -> NvrtcResult {
    // SAFETY: Caller passes valid output pointer.
    unsafe { *sz = 0 };
    NVRTC_SUCCESS
}

unsafe extern "C" fn mock_nvrtc_log(_prog: NvrtcProgram, _buf: *mut c_char) -> NvrtcResult {
    NVRTC_SUCCESS
}

unsafe extern "C" fn mock_nvrtc_destroy(prog: *mut NvrtcProgram) -> NvrtcResult {
    // SAFETY: Caller passes valid pointer.
    unsafe { *prog = ptr::null_mut() };
    NVRTC_SUCCESS
}

fn make_mock_nvrtc() -> NvrtcCompiler {
    NvrtcCompiler::from_symbols(NvrtcSymbols {
        nvrtc_create_program: mock_nvrtc_create,
        nvrtc_compile_program: mock_nvrtc_compile,
        nvrtc_get_ptx_size: mock_nvrtc_ptx_size,
        nvrtc_get_ptx: mock_nvrtc_ptx,
        nvrtc_get_program_log_size: mock_nvrtc_log_size,
        nvrtc_get_program_log: mock_nvrtc_log,
        nvrtc_destroy_program: mock_nvrtc_destroy,
    })
}

fn make_mock_driver() -> Arc<LoadedCudaDriver> {
    let mut syms = mock_runtime_symbols();
    syms.cu_launch_kernel = recording_launch;
    syms.cu_stream_synchronize = recording_sync;
    Arc::new(LoadedCudaDriver::from_symbols(syms))
}

fn temp_cache_dir(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "fire_cuda_ops_dispatch_{tag}_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

#[test]
fn ops_dispatch_launches_all_core_and_wave10_kernels_with_2tier_ptx_cache_and_sync() {
    let _guard = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    launch_log()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clear();
    SYNC_COUNTER.store(0, Ordering::Relaxed);
    COMPILE_COUNTER.store(0, Ordering::Relaxed);

    let cache_dir = temp_cache_dir("all_launchers");
    let drv = make_mock_driver();
    let ctx = CudaContext::from_parts(
        0,
        Arc::clone(&drv),
        Some(make_mock_nvrtc()),
        None,
        Some(cache_dir.clone()),
    )
    .expect("init mock CudaContext");

    let x = ctx.alloc_zeroed(1024).expect("x");
    let y = ctx.alloc_zeroed(1024).expect("y");
    let mut out = ctx.alloc_zeroed(1024).expect("out");
    let mut out_i32 = ctx.alloc_zeroed(1024).expect("out_i32");
    let mut mean_buf = ctx.alloc_zeroed(256).expect("mean");
    let mut rstd_buf = ctx.alloc_zeroed(256).expect("rstd");
    let mut mask_u8 = ctx.alloc_zeroed(256).expect("mask_u8");
    let scales = ctx.alloc_zeroed(256).expect("scales");
    let zeros = ctx.alloc_zeroed(256).expect("zeros");
    let bias = ctx.alloc_zeroed(256).expect("bias");
    let w_packed = ctx.alloc_zeroed(256).expect("w_packed");
    let dq_scales = ctx.alloc_zeroed(256).expect("dq_scales");

    // 1. launch_unary (cold -> memory hit)
    let t1 = ctx
        .launch_unary(&x, &mut out, 0, 64, UnaryOp::Silu, DType::F32)
        .expect("unary cold");
    assert_eq!(t1, PtxCacheHit::Compiled);
    let t2 = ctx
        .launch_unary(&x, &mut out, 0, 64, UnaryOp::Silu, DType::F32)
        .expect("unary warm");
    assert_eq!(t2, PtxCacheHit::Memory);

    // Verify marshaled leading device pointers & grid/block dims.
    {
        let log = launch_log().lock().unwrap_or_else(|e| e.into_inner());
        let rec = log.last().expect("recorded launch");
        assert_eq!(rec.grid, [1, 1, 1]);
        assert_eq!(rec.block, [256, 1, 1]);
        assert_eq!(rec.first_arg_u64, x.device_ptr());
        assert_eq!(rec.second_arg_u64, out.device_ptr());
    }

    // 2. launch_binary_dense
    assert_eq!(
        ctx.launch_binary_dense(&x, &y, &mut out, 0, 0, 128, BinaryOp::Add, DType::F16)
            .expect("binary_dense"),
        PtxCacheHit::Compiled
    );

    // 3. launch_matmul_tiled
    assert_eq!(
        ctx.launch_matmul_tiled(&x, &y, &mut out, 0, 0, 2, 4, 8, 6, DType::BF16)
            .expect("matmul_tiled"),
        PtxCacheHit::Compiled
    );

    // 4. launch_softmax
    assert_eq!(
        ctx.launch_softmax(&x, &mut out, 0, 4, 8, 2, true, DType::F32)
            .expect("softmax"),
        PtxCacheHit::Compiled
    );

    // 5. launch_rms_norm
    assert_eq!(
        ctx.launch_rms_norm(&x, Some(&y), &mut out, 0, 0, 4, 16, 1e-5, DType::F32)
            .expect("rms_norm"),
        PtxCacheHit::Compiled
    );

    // 6. launch_layer_norm
    assert_eq!(
        ctx.launch_layer_norm(
            &x,
            Some(&y),
            Some(&bias),
            &mut out,
            Some(&mut mean_buf),
            Some(&mut rstd_buf),
            0,
            0,
            0,
            4,
            16,
            1e-5,
            DType::F32,
        )
        .expect("layer_norm"),
        PtxCacheHit::Compiled
    );

    // 7. launch_reduce_axis
    assert_eq!(
        ctx.launch_reduce_axis(&x, &mut out, 0, 4, 8, 2, CudaReduceOp::Var, DType::F32)
            .expect("reduce_axis"),
        PtxCacheHit::Compiled
    );

    // 8. launch_int4_linear
    assert_eq!(
        ctx.launch_int4_linear(
            &x,
            &w_packed,
            &scales,
            Some(&zeros),
            Some(&bias),
            &mut out,
            0,
            0,
            0,
            0,
            0,
            4,
            8,
            16,
            8,
            DType::F32,
        )
        .expect("int4_linear"),
        PtxCacheHit::Compiled
    );

    // 9. launch_nf4_linear (with double quantization)
    assert_eq!(
        ctx.launch_nf4_linear(
            &x,
            &w_packed,
            &zeros,
            Some(&dq_scales),
            Some(&bias),
            &mut out,
            0,
            0,
            0,
            0,
            0,
            4,
            8,
            16,
            8,
            4,
            DType::F32,
        )
        .expect("nf4_linear"),
        PtxCacheHit::Compiled
    );

    // 10. launch_fake_quantize_per_tensor
    assert_eq!(
        ctx.launch_fake_quantize_per_tensor(
            &x,
            &mut out,
            Some(&mut mask_u8),
            0,
            64,
            0.05,
            0,
            -128,
            127,
            DType::F32,
        )
        .expect("fake_quantize"),
        PtxCacheHit::Compiled
    );

    // 11. launch_cdist
    assert_eq!(
        ctx.launch_cdist(&x, &y, &mut out, 0, 0, 2, 4, 5, 8, 2.0, DType::F32)
            .expect("cdist"),
        PtxCacheHit::Compiled
    );
    {
        let log = launch_log().lock().unwrap_or_else(|e| e.into_inner());
        let rec = log.last().expect("recorded cdist launch");
        assert_eq!(rec.grid, [1, 1, 2]);
        assert_eq!(rec.block, [16, 16, 1]);
        assert_eq!(rec.first_arg_u64, x.device_ptr());
        assert_eq!(rec.second_arg_u64, y.device_ptr());
    }

    // 12. launch_special_unary
    assert_eq!(
        ctx.launch_special_unary(
            &x,
            &mut out,
            0,
            64,
            CudaSpecialUnaryOp::Digamma,
            0.0,
            DType::F32,
        )
        .expect("special_unary"),
        PtxCacheHit::Compiled
    );

    // 13. launch_special_binary
    assert_eq!(
        ctx.launch_special_binary(
            &x,
            &y,
            &mut out,
            0,
            0,
            64,
            CudaSpecialBinaryOp::LogAddExp,
            DType::F32,
        )
        .expect("special_binary"),
        PtxCacheHit::Compiled
    );

    // 14. launch_bitwise_int (binary And + unary Not with None rhs)
    assert_eq!(
        ctx.launch_bitwise_int(
            &x,
            Some(&y),
            &mut out,
            0,
            0,
            64,
            CudaBitwiseOp::And,
            DType::I32
        )
        .expect("bitwise_and"),
        PtxCacheHit::Compiled
    );
    assert_eq!(
        ctx.launch_bitwise_int(&x, None, &mut out, 0, 0, 64, CudaBitwiseOp::Not, DType::I32)
            .expect("bitwise_not"),
        PtxCacheHit::Memory
    );

    // 15. launch_searchsorted
    assert_eq!(
        ctx.launch_searchsorted(&x, &y, &mut out_i32, 0, 0, 4, 1, 16, 8, true, DType::F32)
            .expect("searchsorted"),
        PtxCacheHit::Compiled
    );

    // 16. launch_masked_reduce
    assert_eq!(
        ctx.launch_masked_reduce(
            &x,
            &mask_u8,
            &mut out,
            0,
            0,
            4,
            8,
            2,
            CudaMaskedReduceOp::Mean,
            DType::F32,
        )
        .expect("masked_reduce"),
        PtxCacheHit::Compiled
    );

    let launches_after_ctx1 = launch_log().lock().unwrap_or_else(|e| e.into_inner()).len();
    assert_eq!(launches_after_ctx1, 18);
    let sync_before = SYNC_COUNTER.load(Ordering::Relaxed);
    assert!(
        sync_before < 18,
        "default-stream async launches must not force per-launch cuStreamSynchronize (got {sync_before})"
    );
    ctx.synchronize().expect("explicit synchronize");
    assert_eq!(SYNC_COUNTER.load(Ordering::Relaxed), sync_before + 1);
    assert_eq!(COMPILE_COUNTER.load(Ordering::Relaxed), 16);

    // Verify Disk tier PTX cache hit on a brand-new CudaContext sharing the same cache_dir!
    let ctx2 = CudaContext::from_parts(
        0,
        drv,
        Some(make_mock_nvrtc()),
        None,
        Some(cache_dir.clone()),
    )
    .expect("init second mock CudaContext");
    let x2 = ctx2.alloc_zeroed(256).expect("x2");
    let mut out2 = ctx2.alloc_zeroed(256).expect("out2");
    let disk_hit = ctx2
        .launch_unary(&x2, &mut out2, 0, 32, UnaryOp::Exp, DType::F32)
        .expect("unary disk hit");
    assert_eq!(disk_hit, PtxCacheHit::Disk);
    assert_eq!(
        COMPILE_COUNTER.load(Ordering::Relaxed),
        16,
        "disk PTX cache hit must not invoke NVRTC"
    );

    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn ops_dispatch_rejects_foreign_pool_bad_shapes_bad_dtypes_and_handles_transfers() {
    let _guard = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    launch_log()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clear();

    let drv = make_mock_driver();
    let ctx_a = CudaContext::from_parts(0, Arc::clone(&drv), Some(make_mock_nvrtc()), None, None)
        .expect("ctx_a");
    let ctx_b =
        CudaContext::from_parts(0, drv, Some(make_mock_nvrtc()), None, None).expect("ctx_b");

    let a = ctx_a
        .alloc_from_bytes(&[1, 2, 3, 4, 5, 6, 7, 8])
        .expect("a");
    let mut b = ctx_a.alloc_zeroed(8).expect("b");
    let mut foreign = ctx_b.alloc_zeroed(8).expect("foreign");

    // Host & D2D transfer helpers round-trip cleanly on mock_vram.
    assert_eq!(
        a.copy_to_host_bytes().expect("buf copy_to_host"),
        vec![1, 2, 3, 4, 5, 6, 7, 8]
    );
    ctx_a.copy_device_to_device(&a, &mut b).expect("d2d");
    assert_eq!(
        ctx_a.copy_to_host_bytes(&b).expect("ctx copy_to_host"),
        vec![1, 2, 3, 4, 5, 6, 7, 8]
    );
    ctx_a
        .write_from_host_bytes(&mut b, &[9, 8, 7, 6, 5, 4, 3, 2])
        .expect("ctx write_from_host");
    assert_eq!(
        b.copy_to_host_bytes().expect("d2h after write"),
        vec![9, 8, 7, 6, 5, 4, 3, 2]
    );

    // Cross-context/pool buffers on the SAME ordinal 0 must return DeviceMismatch!
    assert!(matches!(
        ctx_a.copy_device_to_device(&a, &mut foreign),
        Err(FireError::DeviceMismatch(_))
    ));
    assert!(matches!(
        ctx_a.copy_to_host_bytes(&foreign),
        Err(FireError::DeviceMismatch(_))
    ));
    assert!(matches!(
        ctx_a.write_from_host_bytes(&mut foreign, &[0; 8]),
        Err(FireError::DeviceMismatch(_))
    ));
    assert!(matches!(
        ctx_a.launch_unary(&a, &mut foreign, 0, 2, UnaryOp::Neg, DType::F32),
        Err(FireError::DeviceMismatch(_))
    ));
    assert!(matches!(
        ctx_a.launch_binary_dense(&a, &foreign, &mut b, 0, 0, 2, BinaryOp::Mul, DType::F32),
        Err(FireError::DeviceMismatch(_))
    ));
    assert!(matches!(
        ctx_a.launch_reduce_axis(&foreign, &mut b, 0, 1, 2, 1, CudaReduceOp::Sum, DType::F32),
        Err(FireError::DeviceMismatch(_))
    ));
    assert!(matches!(
        ctx_a.launch_special_unary(
            &foreign,
            &mut b,
            0,
            2,
            CudaSpecialUnaryOp::Erf,
            0.0,
            DType::F32
        ),
        Err(FireError::DeviceMismatch(_))
    ));
    assert!(matches!(
        ctx_a.launch_bitwise_int(
            &a,
            Some(&foreign),
            &mut b,
            0,
            0,
            2,
            CudaBitwiseOp::Xor,
            DType::I32
        ),
        Err(FireError::DeviceMismatch(_))
    ));
    assert!(matches!(
        ctx_a.launch_matmul_tiled(&a, &foreign, &mut b, 0, 0, 1, 1, 2, 1, DType::F32),
        Err(FireError::DeviceMismatch(_))
    ));
    assert!(matches!(
        ctx_a.launch_softmax(&foreign, &mut b, 0, 1, 2, 1, false, DType::F32),
        Err(FireError::DeviceMismatch(_))
    ));
    assert!(matches!(
        ctx_a.launch_rms_norm(&a, Some(&foreign), &mut b, 0, 0, 1, 2, 1e-5, DType::F32),
        Err(FireError::DeviceMismatch(_))
    ));
    assert!(matches!(
        ctx_a.launch_layer_norm(
            &a,
            None,
            Some(&foreign),
            &mut b,
            None,
            None,
            0,
            0,
            0,
            1,
            2,
            1e-5,
            DType::F32,
        ),
        Err(FireError::DeviceMismatch(_))
    ));
    assert!(matches!(
        ctx_a.launch_searchsorted(&foreign, &a, &mut b, 0, 0, 1, 1, 2, 2, false, DType::F32),
        Err(FireError::DeviceMismatch(_))
    ));
    assert!(matches!(
        ctx_a.launch_masked_reduce(
            &a,
            &foreign,
            &mut b,
            0,
            0,
            1,
            2,
            1,
            CudaMaskedReduceOp::Sum,
            DType::F32
        ),
        Err(FireError::DeviceMismatch(_))
    ));

    // DType & parameter validation errors.
    assert!(matches!(
        ctx_a.launch_layer_norm(
            &a,
            None,
            None,
            &mut b,
            Some(&mut ctx_a.alloc_zeroed(4).expect("mean")),
            None,
            0,
            0,
            0,
            1,
            2,
            1e-5,
            DType::F32,
        ),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        ctx_a.launch_int4_linear(
            &a,
            &a,
            &a,
            None,
            None,
            &mut b,
            0,
            0,
            0,
            0,
            0,
            1,
            1,
            5,
            4,
            DType::F32
        ),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        ctx_a.launch_nf4_linear(
            &a,
            &a,
            &a,
            Some(&a),
            None,
            &mut b,
            0,
            0,
            0,
            0,
            0,
            1,
            1,
            2,
            2,
            0,
            DType::F32
        ),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        ctx_a.launch_searchsorted(&a, &a, &mut b, 0, 0, 3, 2, 2, 1, false, DType::F32),
        Err(FireError::ShapeMismatch(_))
    ));
    assert!(matches!(
        ctx_a.launch_unary(&a, &mut b, 0, 2, UnaryOp::Exp, DType::I32),
        Err(FireError::DTypeMismatch(_))
    ));
    assert!(matches!(
        ctx_a.launch_bitwise_int(
            &a,
            Some(&a),
            &mut b,
            0,
            0,
            2,
            CudaBitwiseOp::And,
            DType::F32
        ),
        Err(FireError::DTypeMismatch(_))
    ));
    assert!(matches!(
        ctx_a.launch_bitwise_int(&a, None, &mut b, 0, 0, 2, CudaBitwiseOp::Or, DType::I32),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        ctx_a.launch_fake_quantize_per_tensor(
            &a,
            &mut b,
            None,
            0,
            2,
            0.0,
            0,
            -128,
            127,
            DType::F32
        ),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        ctx_a.launch_cdist(&a, &a, &mut b, 0, 0, 1, 1, 1, 2, -1.0, DType::F32),
        Err(FireError::InvalidArgument(_))
    ));
    // Logit eps param validation: < 0.0 means None, [0.0, 0.5] clamps, else InvalidArgument.
    assert!(ctx_a
        .launch_special_unary(
            &a,
            &mut b,
            0,
            2,
            CudaSpecialUnaryOp::Logit,
            -1.0,
            DType::F32
        )
        .is_ok());
    assert!(ctx_a
        .launch_special_unary(&a, &mut b, 0, 2, CudaSpecialUnaryOp::Logit, 0.0, DType::F32)
        .is_ok());
    assert!(ctx_a
        .launch_special_unary(&a, &mut b, 0, 2, CudaSpecialUnaryOp::Logit, 0.5, DType::F32)
        .is_ok());
    assert!(matches!(
        ctx_a.launch_special_unary(
            &a,
            &mut b,
            0,
            2,
            CudaSpecialUnaryOp::Logit,
            0.51,
            DType::F32
        ),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        ctx_a.launch_special_unary(
            &a,
            &mut b,
            0,
            2,
            CudaSpecialUnaryOp::Logit,
            f32::INFINITY,
            DType::F32
        ),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        ctx_a.launch_special_unary(
            &a,
            &mut b,
            0,
            2,
            CudaSpecialUnaryOp::Logit,
            f32::NAN,
            DType::F32
        ),
        Err(FireError::InvalidArgument(_))
    ));
    launch_log()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clear();
    assert!(matches!(
        ctx_a.launch_unary(&a, &mut b, 0, 100, UnaryOp::Abs, DType::F32),
        Err(FireError::ShapeMismatch(_))
    ));

    // Zero-element launches must succeed without invoking cuLaunchKernel.
    let empty = ctx_a.alloc_zeroed(0).expect("empty");
    let mut empty_out = ctx_a.alloc_zeroed(0).expect("empty_out");
    ctx_a
        .launch_unary(&empty, &mut empty_out, 0, 0, UnaryOp::Relu, DType::F32)
        .expect("zero-elem unary");
    ctx_a
        .launch_matmul_tiled(&empty, &empty, &mut empty_out, 0, 0, 0, 4, 4, 4, DType::F32)
        .expect("zero-batch matmul");
    assert_eq!(
        launch_log().lock().unwrap_or_else(|e| e.into_inner()).len(),
        0
    );
}

#[test]
fn cuda_context_for_ordinal_never_panics_when_cuda_unavailable() {
    let _guard = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let res_oob = cuda_context_for_ordinal(usize::MAX);
    assert!(matches!(res_oob, Err(FireError::BackendUnavailable(_))));
    assert!(existing_cuda_context(usize::MAX).is_none());
    if !crate::cuda::cuda_is_available() {
        assert!(matches!(
            cuda_context_for_ordinal(0),
            Err(FireError::BackendUnavailable(_))
        ));
        assert!(existing_cuda_context(0).is_none());
    }
}

#[test]
fn mock_cuda_context_registry_roundtrip_and_real_math_execution() {
    let _guard = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let test_ord = 777usize;
    let ctx = new_mock_cuda_context(test_ord).expect("mock cuda context");
    let mock_guard = MockCudaContextGuard::install(test_ord, Arc::clone(&ctx));
    assert!(mock_guard.previous().is_none());

    let resolved = cuda_context_for_ordinal(test_ord).expect("resolve installed mock context");
    assert!(Arc::ptr_eq(&ctx, &resolved));

    let x_bytes: Vec<u8> = [1.0f32, -2.0, 3.0, -4.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let x_buf = ctx.alloc_from_bytes(&x_bytes).expect("alloc x");
    let mut out_buf = ctx.alloc_zeroed(16).expect("alloc out");
    ctx.launch_unary(&x_buf, &mut out_buf, 0, 4, UnaryOp::Relu, DType::F32)
        .expect("mock launch_unary");
    let got: Vec<f32> = out_buf
        .copy_to_host_bytes()
        .expect("d2h")
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect();
    assert_eq!(got, vec![1.0, 0.0, 3.0, 0.0]);

    let removed = mock_guard.remove();
    assert!(removed.is_some());
    assert!(existing_cuda_context(test_ord).is_none());
}

#[test]
fn wave13_cuda_17dtype_cast_copy_and_int_ops_execute_natively() {
    let ctx = new_mock_cuda_context(0).expect("mock cuda ctx");
    let sh = fire_types::Shape::new(&[4]);
    let st = fire_types::Strides::contiguous(&sh);

    // 17x17 cast: verify every (src, dst) pair succeeds on mock CUDA without fallback.
    for &src_dt in &DType::ALL {
        let mut raw = vec![0u8; 4 * src_dt.byte_size()];
        for i in 0..4 {
            if src_dt == DType::F32 {
                raw[i * 4..(i + 1) * 4].copy_from_slice(&(i as f32 + 1.0).to_le_bytes());
            } else if src_dt == DType::I16 {
                raw[i * 2..(i + 1) * 2].copy_from_slice(&(i as i16 + 1).to_le_bytes());
            } else if src_dt == DType::U16 {
                raw[i * 2..(i + 1) * 2].copy_from_slice(&(i as u16 + 1).to_le_bytes());
            } else if src_dt == DType::U32 {
                raw[i * 4..(i + 1) * 4].copy_from_slice(&(i as u32 + 1).to_le_bytes());
            } else if src_dt == DType::U64 {
                raw[i * 8..(i + 1) * 8].copy_from_slice(&(i as u64 + 1).to_le_bytes());
            }
        }
        let src_buf = StorageBuffer::Cuda(ctx.alloc_from_bytes(&raw).expect("src"));
        let view = TensorView {
            buf: &src_buf,
            shape: &sh,
            strides: &st,
            offset: 0,
            dtype: src_dt,
        };
        for &dst_dt in &DType::ALL {
            let out = ctx.run_cast_dtype(view, dst_dt).expect("17x17 cast");
            assert_eq!(out.len(), 4 * dst_dt.byte_size());
        }
    }

    // I16 unary, binary, bitwise, compare, reduce, where, gather, index_select
    let a_i16: Vec<u8> = [-4i16, 2, -6, 8]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let b_i16: Vec<u8> = [2i16, 3, 2, 1]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let a_buf = ctx.alloc_from_bytes(&a_i16).expect("a_i16");
    let b_buf = ctx.alloc_from_bytes(&b_i16).expect("b_i16");
    let mut out_i16 = ctx.alloc_zeroed(8).expect("out_i16");

    ctx.launch_unary(&a_buf, &mut out_i16, 0, 4, UnaryOp::Abs, DType::I16)
        .expect("i16 abs");
    let abs_vals: Vec<i16> = out_i16
        .read_to_host_bytes()
        .expect("d2h")
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| i16::from_le_bytes(*c))
        .collect();
    assert_eq!(abs_vals, vec![4, 2, 6, 8]);

    ctx.launch_binary_dense(
        &a_buf,
        &b_buf,
        &mut out_i16,
        0,
        0,
        4,
        BinaryOp::Add,
        DType::I16,
    )
    .expect("i16 add");
    let add_vals: Vec<i16> = out_i16
        .read_to_host_bytes()
        .expect("d2h")
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| i16::from_le_bytes(*c))
        .collect();
    assert_eq!(add_vals, vec![-2, 5, -4, 9]);

    ctx.launch_bitwise_int(
        &a_buf,
        Some(&b_buf),
        &mut out_i16,
        0,
        0,
        4,
        CudaBitwiseOp::Xor,
        DType::I16,
    )
    .expect("i16 xor");
    let xor_vals: Vec<i16> = out_i16
        .read_to_host_bytes()
        .expect("d2h")
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| i16::from_le_bytes(*c))
        .collect();
    assert_eq!(xor_vals, vec![-4 ^ 2, 2 ^ 3, -6 ^ 2, 8 ^ 1]);

    let sa = StorageBuffer::Cuda(a_buf);
    let sb = StorageBuffer::Cuda(b_buf);
    let va = TensorView {
        buf: &sa,
        shape: &sh,
        strides: &st,
        offset: 0,
        dtype: DType::I16,
    };
    let vb = TensorView {
        buf: &sb,
        shape: &sh,
        strides: &st,
        offset: 0,
        dtype: DType::I16,
    };
    let cmp = ctx.run_int_compare(va, vb, 2).expect("i16 lt");
    assert_eq!(cmp.read_to_host_bytes().expect("d2h"), vec![1, 1, 1, 0]);

    let sum = ctx
        .run_int_reduce17(va, 0, 0, DType::I64)
        .expect("i16 sum -> i64");
    let sum_bytes = sum.read_to_host_bytes().expect("d2h");
    assert_eq!(
        i64::from_le_bytes([
            sum_bytes[0],
            sum_bytes[1],
            sum_bytes[2],
            sum_bytes[3],
            sum_bytes[4],
            sum_bytes[5],
            sum_bytes[6],
            sum_bytes[7],
        ]),
        0
    );

    let cond_sb = StorageBuffer::Cuda(cmp);
    let vcond = TensorView {
        buf: &cond_sb,
        shape: &sh,
        strides: &st,
        offset: 0,
        dtype: DType::Bool,
    };
    let wh = ctx.run_where17(vcond, va, vb).expect("i16 where");
    let wh_vals: Vec<i16> = wh
        .read_to_host_bytes()
        .expect("d2h")
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| i16::from_le_bytes(*c))
        .collect();
    assert_eq!(wh_vals, vec![-4, 2, -6, 1]);

    let idx_sh = fire_types::Shape::new(&[2]);
    let idx_st = fire_types::Strides::contiguous(&idx_sh);
    let idx_bytes: Vec<u8> = [3i32, 0].iter().flat_map(|v| v.to_le_bytes()).collect();
    let idx_sb = StorageBuffer::Cuda(ctx.alloc_from_bytes(&idx_bytes).expect("idx"));
    let vidx = TensorView {
        buf: &idx_sb,
        shape: &idx_sh,
        strides: &idx_st,
        offset: 0,
        dtype: DType::I32,
    };
    let gath = ctx.run_gather17(va, 0, vidx).expect("i16 gather");
    let gath_vals: Vec<i16> = gath
        .read_to_host_bytes()
        .expect("d2h")
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| i16::from_le_bytes(*c))
        .collect();
    assert_eq!(gath_vals, vec![8, -4]);

    let isel = ctx
        .run_index_select17(va, 0, vidx)
        .expect("i16 index_select");
    let isel_vals: Vec<i16> = isel
        .read_to_host_bytes()
        .expect("d2h")
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| i16::from_le_bytes(*c))
        .collect();
    assert_eq!(isel_vals, vec![8, -4]);
}

#[test]
fn cublas_mixed_f16_to_f32_and_bf16_latch_behavior() {
    let _guard = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = new_mock_cuda_context(0).expect("mock cuda ctx");

    // Mixed-precision F16 inputs -> F32 output must not overflow F16 max (65504.0):
    // dot([128.0; 8], [128.0; 8]) = 8 * 16384 = 131072.0.
    let h128 = DType::f32_to_f16_bits(128.0).to_le_bytes();
    let mut ab_bytes = Vec::with_capacity(16);
    for _ in 0..8 {
        ab_bytes.extend_from_slice(&h128);
    }
    let a_buf = ctx.alloc_from_bytes(&ab_bytes).expect("a_f16");
    let b_buf = ctx.alloc_from_bytes(&ab_bytes).expect("b_f16");
    let mut c_f32 = ctx.pool.alloc_uninit(4).expect("c_f32");
    ctx.cublas_gemm_row_major_mixed_c(
        &a_buf,
        &b_buf,
        &mut c_f32,
        crate::cuda::CublasGemmParams {
            batch_count: 1,
            m: 1,
            n: 1,
            k: 8,
            a_offset: 0,
            b_offset: 0,
            c_offset: 0,
            trans_a: false,
            trans_b: true,
            lda: 8,
            ldb: 8,
            ldc: 1,
            stride_a: 8,
            stride_b: 8,
            stride_c: 1,
            alpha: 1.0,
            beta: 0.0,
            dtype: DType::F16,
        },
        DType::F32,
    )
    .expect("mixed F16->F32 GEMM");
    let out_bytes = c_f32.read_to_host_bytes().expect("d2h c_f32");
    let out_val = f32::from_le_bytes([out_bytes[0], out_bytes[1], out_bytes[2], out_bytes[3]]);
    assert!(
        (out_val - 131_072.0).abs() < 1e-2,
        "expected 131072.0 in F32 output, got {out_val}"
    );

    // Normal mock BF16 GEMM succeeds directly and must NOT latch `bf16_gemm_ex_unsupported`.
    let bf2 = DType::f32_to_bf16_bits(2.0).to_le_bytes();
    let mut bf_bytes = Vec::with_capacity(8);
    for _ in 0..4 {
        bf_bytes.extend_from_slice(&bf2);
    }
    let a_bf = ctx.alloc_from_bytes(&bf_bytes).expect("a_bf16");
    let mut c_bf = ctx.pool.alloc_uninit(8).expect("c_bf16");
    ctx.cublas_gemm_row_major(
        &a_bf,
        &a_bf,
        &mut c_bf,
        crate::cuda::CublasGemmParams {
            batch_count: 1,
            m: 2,
            n: 2,
            k: 2,
            a_offset: 0,
            b_offset: 0,
            c_offset: 0,
            trans_a: false,
            trans_b: true,
            lda: 2,
            ldb: 2,
            ldc: 2,
            stride_a: 4,
            stride_b: 4,
            stride_c: 4,
            alpha: 1.0,
            beta: 0.0,
            dtype: DType::BF16,
        },
    )
    .expect("mock bf16 gemm");
    assert!(
        !ctx.bf16_gemm_ex_unsupported
            .load(std::sync::atomic::Ordering::Relaxed),
        "successful BF16 GemmEx must not latch bf16_gemm_ex_unsupported"
    );
}
