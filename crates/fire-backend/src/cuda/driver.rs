//! Runtime-loaded CUDA Driver API (`nvcuda.dll` / `libcuda.so.1` / `libcuda.dylib`) and optional
//! cuBLAS (`cublas64_12.dll` / `libcublas.so.12`) FFI bindings via `libloading` with zero
//! compile-time CUDA SDK dependencies.

use std::ffi::{c_char, c_int, c_uint, c_void};
use std::fmt;
use std::ptr;

use fire_types::{FireError, FireResult};
use libloading::Library;

/// CUDA Driver API status code (`CUresult`); `0` (`CUDA_SUCCESS`) indicates success.
pub type CuResult = c_int;

/// CUDA Driver API device handle (`CUdevice`, C `int`).
pub type CuDevice = c_int;

/// CUDA 64-bit device memory pointer (`CUdeviceptr_v2`).
pub type CuDevicePtr = u64;

/// Opaque CUDA Driver API context handle (`CUcontext`).
pub type CuContext = *mut c_void;

/// Opaque CUDA Driver API module handle (`CUmodule`).
pub type CuModule = *mut c_void;

/// Opaque CUDA Driver API kernel function handle (`CUfunction`).
pub type CuFunction = *mut c_void;

/// Opaque CUDA Driver API stream handle (`CUstream`).
pub type CuStream = *mut c_void;

/// Opaque CUDA Driver API event handle (`CUevent`).
pub type CuEvent = *mut c_void;

/// Opaque CUDA Driver API graph handle (`CUgraph`).
pub type CuGraph = *mut c_void;

/// Opaque CUDA Driver API executable graph handle (`CUgraphExec`).
pub type CuGraphExec = *mut c_void;

/// CUDA Driver API stream capture mode enum (`CUstreamCaptureMode`).
pub type CuStreamCaptureMode = c_int;

/// C-style CUDA Driver API status alias (`CUresult`).
#[allow(non_camel_case_types)]
pub type CUresult = CuResult;

/// C-style CUDA 64-bit device pointer alias (`CUdeviceptr`).
#[allow(non_camel_case_types)]
pub type CUdeviceptr = CuDevicePtr;

/// C-style opaque CUDA stream handle alias (`CUstream`).
#[allow(non_camel_case_types)]
pub type CUstream = CuStream;

/// C-style opaque CUDA event handle alias (`CUevent`).
#[allow(non_camel_case_types)]
pub type CUevent = CuEvent;

/// C-style opaque CUDA graph handle alias (`CUgraph`).
#[allow(non_camel_case_types)]
pub type CUgraph = CuGraph;

/// C-style opaque CUDA executable graph handle alias (`CUgraphExec`).
#[allow(non_camel_case_types)]
pub type CUgraphExec = CuGraphExec;

/// cuBLAS status code (`cublasStatus_t`); `0` (`CUBLAS_STATUS_SUCCESS`) indicates success.
pub type CublasStatus = c_int;

/// Opaque cuBLAS library handle (`cublasHandle_t`).
pub type CublasHandle = *mut c_void;

/// cuBLAS matrix transpose operation enum (`cublasOperation_t`).
pub type CublasOperation = c_int;

/// Opaque cuBLASLt library handle (`cublasLtHandle_t`).
pub type CublasLtHandle = *mut c_void;

/// Opaque cuBLASLt matrix multiplication descriptor (`cublasLtMatmulDesc_t`).
pub type CublasLtMatmulDesc = *mut c_void;

/// Opaque cuBLASLt matrix layout descriptor (`cublasLtMatrixLayout_t`).
pub type CublasLtMatrixLayout = *mut c_void;

/// Opaque cuBLASLt matrix multiplication preference descriptor (`cublasLtMatmulPreference_t`).
pub type CublasLtMatmulPreference = *mut c_void;

/// CUDA Driver API success status (`CUDA_SUCCESS`).
pub const CUDA_SUCCESS: CuResult = 0;

/// CUDA Driver API `CUDA_ERROR_NOT_INITIALIZED`.
pub const CUDA_ERROR_NOT_INITIALIZED: CuResult = 3;

/// CUDA Driver API `CUDA_ERROR_NO_DEVICE`.
pub const CUDA_ERROR_NO_DEVICE: CuResult = 100;

/// CUDA Driver API `CUDA_ERROR_NOT_READY` (async stream/event work still in progress).
pub const CUDA_ERROR_NOT_READY: CuResult = 600;

/// Default automatic scheduling flag for `cuCtxCreate_v2`.
pub const CU_CTX_SCHED_AUTO: c_uint = 0;

/// Default stream creation flag (`CU_STREAM_DEFAULT`).
pub const CU_STREAM_DEFAULT: c_uint = 0;

/// Non-blocking stream creation flag (`CU_STREAM_NON_BLOCKING`).
pub const CU_STREAM_NON_BLOCKING: c_uint = 1;

/// Default event creation flag with timing enabled (`CU_EVENT_DEFAULT`).
pub const CU_EVENT_DEFAULT: c_uint = 0;

/// Blocking synchronization event creation flag (`CU_EVENT_BLOCKING_SYNC`).
pub const CU_EVENT_BLOCKING_SYNC: c_uint = 1;

/// Disable event timing flag (`CU_EVENT_DISABLE_TIMING`) for lower-overhead sync events.
pub const CU_EVENT_DISABLE_TIMING: c_uint = 2;

/// Global stream capture mode (`CU_STREAM_CAPTURE_MODE_GLOBAL`).
pub const CU_STREAM_CAPTURE_MODE_GLOBAL: CuStreamCaptureMode = 0;

/// Thread-local stream capture mode (`CU_STREAM_CAPTURE_MODE_THREAD_LOCAL`).
pub const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: CuStreamCaptureMode = 1;

/// Relaxed stream capture mode (`CU_STREAM_CAPTURE_MODE_RELAXED`).
pub const CU_STREAM_CAPTURE_MODE_RELAXED: CuStreamCaptureMode = 2;

/// cuBLAS success status (`CUBLAS_STATUS_SUCCESS`).
pub const CUBLAS_STATUS_SUCCESS: CublasStatus = 0;

/// cuBLAS non-transposed matrix operation (`CUBLAS_OP_N`).
pub const CUBLAS_OP_N: CublasOperation = 0;

/// cuBLAS transposed matrix operation (`CUBLAS_OP_T`).
pub const CUBLAS_OP_T: CublasOperation = 1;

/// cuBLAS conjugate-transposed matrix operation (`CUBLAS_OP_C`).
pub const CUBLAS_OP_C: CublasOperation = 2;

/// CUDA data type constant for IEEE-754 single-precision float (`CUDA_R_32F`).
pub const CUDA_R_32F: c_int = 0;

/// CUDA data type constant for IEEE-754 half-precision float (`CUDA_R_16F`).
pub const CUDA_R_16F: c_int = 2;

/// CUDA data type constant for bfloat16 (`CUDA_R_16BF`).
pub const CUDA_R_16BF: c_int = 14;

/// cuBLAS FP32 accumulation compute type (`CUBLAS_COMPUTE_32F`).
pub const CUBLAS_COMPUTE_32F: c_int = 68;

/// cuBLAS default GEMM algorithm selector (`CUBLAS_GEMM_DEFAULT`).
pub const CUBLAS_GEMM_DEFAULT: c_int = -1;

/// cuBLAS default Tensor Core GEMM algorithm selector (`CUBLAS_GEMM_DEFAULT_TENSOR_OP`).
pub const CUBLAS_GEMM_DEFAULT_TENSOR_OP: c_int = 99;

/// CUDA data type constant for FP8 E4M3 (`CUDA_R_8F_E4M3`).
pub const CUDA_R_8F_E4M3: c_int = 28;

/// CUDA data type constant for FP8 E5M2 (`CUDA_R_8F_E5M2`).
pub const CUDA_R_8F_E5M2: c_int = 29;

/// cuBLASLt matmul descriptor attribute: matrix A transpose op (`CUBLASLT_MATMUL_DESC_TRANSA`).
pub const CUBLASLT_MATMUL_DESC_TRANSA: c_int = 3;

/// cuBLASLt matmul descriptor attribute: matrix B transpose op (`CUBLASLT_MATMUL_DESC_TRANSB`).
pub const CUBLASLT_MATMUL_DESC_TRANSB: c_int = 4;

/// cuBLASLt matmul descriptor attribute: epilogue kind (`CUBLASLT_MATMUL_DESC_EPILOGUE`).
pub const CUBLASLT_MATMUL_DESC_EPILOGUE: c_int = 7;

/// cuBLASLt matmul descriptor attribute: device bias vector pointer (`CUBLASLT_MATMUL_DESC_BIAS_POINTER`).
pub const CUBLASLT_MATMUL_DESC_BIAS_POINTER: c_int = 8;

/// cuBLASLt matmul descriptor attribute: device A scale pointer (`CUBLASLT_MATMUL_DESC_A_SCALE_POINTER`).
pub const CUBLASLT_MATMUL_DESC_A_SCALE_POINTER: c_int = 17;

/// cuBLASLt matmul descriptor attribute: device B scale pointer (`CUBLASLT_MATMUL_DESC_B_SCALE_POINTER`).
pub const CUBLASLT_MATMUL_DESC_B_SCALE_POINTER: c_int = 18;

/// cuBLASLt matmul descriptor attribute: FP8 fast accumulation (`i8`, `CUBLASLT_MATMUL_DESC_FAST_ACCUM`).
pub const CUBLASLT_MATMUL_DESC_FAST_ACCUM: c_int = 25;

/// cuBLASLt matmul descriptor attribute: bias data type (`CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE`).
pub const CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE: c_int = 26;

/// cuBLASLt default epilogue (`CUBLASLT_EPILOGUE_DEFAULT`).
pub const CUBLASLT_EPILOGUE_DEFAULT: c_int = 1;

/// cuBLASLt bias-add epilogue (`CUBLASLT_EPILOGUE_BIAS`).
pub const CUBLASLT_EPILOGUE_BIAS: c_int = 4;

/// cuBLASLt matmul preference attribute: max workspace bytes (`u64`, `CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES`).
pub const CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES: c_int = 1;

/// Opaque 64-byte cuBLASLt matmul algorithm descriptor (`cublasLtMatmulAlgo_t`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CublasLtMatmulAlgo {
    pub data: [u64; 8],
}

/// 96-byte cuBLASLt matmul heuristic search result (`cublasLtMatmulHeuristicResult_t`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CublasLtMatmulHeuristicResult {
    pub algo: CublasLtMatmulAlgo,
    pub workspace_size: usize,
    pub state: CublasStatus,
    pub waves_count: f32,
    pub reserved: [c_int; 4],
}

impl Default for CublasLtMatmulHeuristicResult {
    fn default() -> Self {
        Self {
            algo: CublasLtMatmulAlgo::default(),
            workspace_size: 0,
            state: CUBLAS_STATUS_SUCCESS,
            waves_count: 0.0,
            reserved: [0; 4],
        }
    }
}

// --- CUDA Driver API discovery function pointer signatures ---

pub type FnCuInit = unsafe extern "system" fn(flags: c_uint) -> CuResult;
pub type FnCuDriverGetVersion = unsafe extern "system" fn(driver_version: *mut c_int) -> CuResult;
pub type FnCuDeviceGetCount = unsafe extern "system" fn(count: *mut c_int) -> CuResult;
pub type FnCuDeviceGet =
    unsafe extern "system" fn(device: *mut CuDevice, ordinal: c_int) -> CuResult;
pub type FnCuDeviceGetName =
    unsafe extern "system" fn(name: *mut c_char, len: c_int, dev: CuDevice) -> CuResult;
pub type FnCuDeviceTotalMemV2 =
    unsafe extern "system" fn(bytes: *mut usize, dev: CuDevice) -> CuResult;
pub type FnCuDeviceTotalMemV1 =
    unsafe extern "system" fn(bytes: *mut c_uint, dev: CuDevice) -> CuResult;

// --- CUDA Driver API runtime execution function pointer signatures ---

pub type FnCuCtxCreate =
    unsafe extern "system" fn(pctx: *mut CuContext, flags: c_uint, dev: CuDevice) -> CuResult;
pub type FnCuCtxDestroy = unsafe extern "system" fn(ctx: CuContext) -> CuResult;
pub type FnCuCtxSetCurrent = unsafe extern "system" fn(ctx: CuContext) -> CuResult;
pub type FnCuMemAlloc =
    unsafe extern "system" fn(dptr: *mut CuDevicePtr, bytesize: usize) -> CuResult;
pub type FnCuMemFree = unsafe extern "system" fn(dptr: CuDevicePtr) -> CuResult;
pub type FnCuMemcpyHtoD = unsafe extern "system" fn(
    dst_device: CuDevicePtr,
    src_host: *const c_void,
    byte_count: usize,
) -> CuResult;
pub type FnCuMemcpyDtoH = unsafe extern "system" fn(
    dst_host: *mut c_void,
    src_device: CuDevicePtr,
    byte_count: usize,
) -> CuResult;
pub type FnCuMemcpyDtoD = unsafe extern "system" fn(
    dst_device: CuDevicePtr,
    src_device: CuDevicePtr,
    byte_count: usize,
) -> CuResult;
pub type FnCuMemsetD8 =
    unsafe extern "system" fn(dst_device: CuDevicePtr, uc: u8, n: usize) -> CuResult;
pub type FnCuModuleLoadData =
    unsafe extern "system" fn(module: *mut CuModule, image: *const c_void) -> CuResult;
pub type FnCuModuleUnload = unsafe extern "system" fn(hmod: CuModule) -> CuResult;
pub type FnCuModuleGetFunction = unsafe extern "system" fn(
    hfunc: *mut CuFunction,
    hmod: CuModule,
    name: *const c_char,
) -> CuResult;
pub type FnCuLaunchKernel = unsafe extern "system" fn(
    f: CuFunction,
    grid_dim_x: c_uint,
    grid_dim_y: c_uint,
    grid_dim_z: c_uint,
    block_dim_x: c_uint,
    block_dim_y: c_uint,
    block_dim_z: c_uint,
    shared_mem_bytes: c_uint,
    h_stream: CuStream,
    kernel_params: *mut *mut c_void,
    extra: *mut *mut c_void,
) -> CuResult;
pub type FnCuStreamCreate =
    unsafe extern "system" fn(ph_stream: *mut CuStream, flags: c_uint) -> CuResult;
pub type FnCuStreamCreateWithPriority =
    unsafe extern "system" fn(ph_stream: *mut CuStream, flags: c_uint, priority: c_int) -> CuResult;
pub type FnCuStreamDestroy = unsafe extern "system" fn(h_stream: CuStream) -> CuResult;
pub type FnCuStreamSynchronize = unsafe extern "system" fn(h_stream: CuStream) -> CuResult;
pub type FnCuStreamQuery = unsafe extern "system" fn(h_stream: CuStream) -> CuResult;
pub type FnCuStreamWaitEvent =
    unsafe extern "system" fn(h_stream: CuStream, h_event: CuEvent, flags: c_uint) -> CuResult;
pub type FnCuCtxSynchronize = unsafe extern "system" fn() -> CuResult;

// --- Optional CUDA Driver API event, pinned host, async memcpy & graph signatures ---

pub type FnCuEventCreate =
    unsafe extern "system" fn(ph_event: *mut CuEvent, flags: c_uint) -> CuResult;
pub type FnCuEventDestroy = unsafe extern "system" fn(h_event: CuEvent) -> CuResult;
pub type FnCuEventRecord =
    unsafe extern "system" fn(h_event: CuEvent, h_stream: CuStream) -> CuResult;
pub type FnCuEventSynchronize = unsafe extern "system" fn(h_event: CuEvent) -> CuResult;
pub type FnCuEventQuery = unsafe extern "system" fn(h_event: CuEvent) -> CuResult;
pub type FnCuEventElapsedTime = unsafe extern "system" fn(
    p_milliseconds: *mut f32,
    h_start: CuEvent,
    h_end: CuEvent,
) -> CuResult;

pub type FnCuMemAllocHost =
    unsafe extern "system" fn(pp: *mut *mut c_void, bytesize: usize) -> CuResult;
pub type FnCuMemFreeHost = unsafe extern "system" fn(p: *mut c_void) -> CuResult;
pub type FnCuMemcpyHtoDAsync = unsafe extern "system" fn(
    dst_device: CuDevicePtr,
    src_host: *const c_void,
    byte_count: usize,
    h_stream: CuStream,
) -> CuResult;
pub type FnCuMemcpyDtoHAsync = unsafe extern "system" fn(
    dst_host: *mut c_void,
    src_device: CuDevicePtr,
    byte_count: usize,
    h_stream: CuStream,
) -> CuResult;
pub type FnCuMemcpyDtoDAsync = unsafe extern "system" fn(
    dst_device: CuDevicePtr,
    src_device: CuDevicePtr,
    byte_count: usize,
    h_stream: CuStream,
) -> CuResult;
pub type FnCuMemsetD8Async = unsafe extern "system" fn(
    dst_device: CuDevicePtr,
    uc: u8,
    n: usize,
    h_stream: CuStream,
) -> CuResult;

pub type FnCuStreamBeginCapture =
    unsafe extern "system" fn(h_stream: CuStream, mode: CuStreamCaptureMode) -> CuResult;
pub type FnCuStreamEndCapture =
    unsafe extern "system" fn(h_stream: CuStream, ph_graph: *mut CuGraph) -> CuResult;
pub type FnCuGraphInstantiateWithFlags = unsafe extern "system" fn(
    ph_graph_exec: *mut CuGraphExec,
    h_graph: CuGraph,
    flags: u64,
) -> CuResult;
pub type FnCuGraphInstantiateV2 = unsafe extern "system" fn(
    ph_graph_exec: *mut CuGraphExec,
    h_graph: CuGraph,
    ph_error_node: *mut *mut c_void,
    log_buffer: *mut c_char,
    buffer_size: usize,
) -> CuResult;
pub type FnCuGraphLaunch =
    unsafe extern "system" fn(h_graph_exec: CuGraphExec, h_stream: CuStream) -> CuResult;
pub type FnCuGraphDestroy = unsafe extern "system" fn(h_graph: CuGraph) -> CuResult;
pub type FnCuGraphExecDestroy = unsafe extern "system" fn(h_graph_exec: CuGraphExec) -> CuResult;

// --- Optional cuBLAS function pointer signatures ---

pub type FnCublasCreate = unsafe extern "system" fn(handle: *mut CublasHandle) -> CublasStatus;
pub type FnCublasDestroy = unsafe extern "system" fn(handle: CublasHandle) -> CublasStatus;
pub type FnCublasSetStream =
    unsafe extern "system" fn(handle: CublasHandle, stream_id: CuStream) -> CublasStatus;
pub type FnCublasSetWorkspace = unsafe extern "system" fn(
    handle: CublasHandle,
    workspace: *mut c_void,
    workspace_size_in_bytes: usize,
) -> CublasStatus;
pub type FnCublasSgemm = unsafe extern "system" fn(
    handle: CublasHandle,
    transa: CublasOperation,
    transb: CublasOperation,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: *const f32,
    a: *const f32,
    lda: c_int,
    b: *const f32,
    ldb: c_int,
    beta: *const f32,
    c: *mut f32,
    ldc: c_int,
) -> CublasStatus;
pub type CublasSgemmStridedBatchedFn = unsafe extern "system" fn(
    handle: CublasHandle,
    transa: c_int,
    transb: c_int,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: *const f32,
    a: *const f32,
    lda: c_int,
    stride_a: i64,
    b: *const f32,
    ldb: c_int,
    stride_b: i64,
    beta: *const f32,
    c: *mut f32,
    ldc: c_int,
    stride_c: i64,
    batch_count: c_int,
) -> CublasStatus;
pub type CublasGemmExFn = unsafe extern "system" fn(
    handle: CublasHandle,
    transa: c_int,
    transb: c_int,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: *const c_void,
    a: *const c_void,
    a_type: c_int,
    lda: c_int,
    b: *const c_void,
    b_type: c_int,
    ldb: c_int,
    beta: *const c_void,
    c: *mut c_void,
    c_type: c_int,
    ldc: c_int,
    compute_type: c_int,
    algo: c_int,
) -> CublasStatus;
pub type CublasGemmStridedBatchedExFn = unsafe extern "system" fn(
    handle: CublasHandle,
    transa: c_int,
    transb: c_int,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: *const c_void,
    a: *const c_void,
    a_type: c_int,
    lda: c_int,
    stride_a: i64,
    b: *const c_void,
    b_type: c_int,
    ldb: c_int,
    stride_b: i64,
    beta: *const c_void,
    c: *mut c_void,
    c_type: c_int,
    ldc: c_int,
    stride_c: i64,
    batch_count: c_int,
    compute_type: c_int,
    algo: c_int,
) -> CublasStatus;

pub type FnCublasLtCreate =
    unsafe extern "system" fn(light_handle: *mut CublasLtHandle) -> CublasStatus;
pub type FnCublasLtDestroy =
    unsafe extern "system" fn(light_handle: CublasLtHandle) -> CublasStatus;
pub type FnCublasLtMatmulDescCreate = unsafe extern "system" fn(
    matmul_desc: *mut CublasLtMatmulDesc,
    compute_type: c_int,
    scale_type: c_int,
) -> CublasStatus;
pub type FnCublasLtMatmulDescDestroy =
    unsafe extern "system" fn(matmul_desc: CublasLtMatmulDesc) -> CublasStatus;
pub type FnCublasLtMatmulDescSetAttribute = unsafe extern "system" fn(
    matmul_desc: CublasLtMatmulDesc,
    attr: c_int,
    buf: *const c_void,
    size_in_bytes: usize,
) -> CublasStatus;
pub type FnCublasLtMatrixLayoutCreate = unsafe extern "system" fn(
    mat_layout: *mut CublasLtMatrixLayout,
    data_type: c_int,
    rows: u64,
    cols: u64,
    ld: i64,
) -> CublasStatus;
pub type FnCublasLtMatrixLayoutDestroy =
    unsafe extern "system" fn(mat_layout: CublasLtMatrixLayout) -> CublasStatus;
pub type FnCublasLtMatmulPreferenceCreate =
    unsafe extern "system" fn(pref: *mut CublasLtMatmulPreference) -> CublasStatus;
pub type FnCublasLtMatmulPreferenceDestroy =
    unsafe extern "system" fn(pref: CublasLtMatmulPreference) -> CublasStatus;
pub type FnCublasLtMatmulPreferenceSetAttribute = unsafe extern "system" fn(
    pref: CublasLtMatmulPreference,
    attr: c_int,
    buf: *const c_void,
    size_in_bytes: usize,
) -> CublasStatus;
pub type FnCublasLtMatmulAlgoGetHeuristic = unsafe extern "system" fn(
    light_handle: CublasLtHandle,
    operation_desc: CublasLtMatmulDesc,
    a_desc: CublasLtMatrixLayout,
    b_desc: CublasLtMatrixLayout,
    c_desc: CublasLtMatrixLayout,
    d_desc: CublasLtMatrixLayout,
    preference: CublasLtMatmulPreference,
    requested_algo_count: c_int,
    heuristic_results_array: *mut CublasLtMatmulHeuristicResult,
    return_algo_count: *mut c_int,
) -> CublasStatus;
pub type FnCublasLtMatmul = unsafe extern "system" fn(
    light_handle: CublasLtHandle,
    compute_desc: CublasLtMatmulDesc,
    alpha: *const c_void,
    a: *const c_void,
    a_desc: CublasLtMatrixLayout,
    b: *const c_void,
    b_desc: CublasLtMatrixLayout,
    beta: *const c_void,
    c: *const c_void,
    c_desc: CublasLtMatrixLayout,
    d: *mut c_void,
    d_desc: CublasLtMatrixLayout,
    algo: *const CublasLtMatmulAlgo,
    workspace: *mut c_void,
    workspace_size_in_bytes: usize,
    stream: CuStream,
) -> CublasStatus;

/// Version-dispatched `cuDeviceTotalMem_v2` / `cuDeviceTotalMem` entry point.
#[derive(Clone, Copy)]
pub enum TotalMemFn {
    V2(FnCuDeviceTotalMemV2),
    V1(FnCuDeviceTotalMemV1),
}

impl TotalMemFn {
    /// Queries total global device memory in bytes for a valid `CUdevice` handle.
    ///
    /// # Safety
    /// `dev` must be a valid `CUdevice` obtained from `cuDeviceGet` on the same loaded driver.
    pub unsafe fn query(self, dev: CuDevice) -> Option<usize> {
        match self {
            Self::V2(f) => {
                let mut bytes: usize = 0;
                // SAFETY: Caller guarantees `dev` is a valid CUDA device handle and `&mut bytes`
                // is a valid, properly aligned pointer to `size_t` (`usize`).
                let res = unsafe { f(&mut bytes, dev) };
                (res == CUDA_SUCCESS).then_some(bytes)
            }
            Self::V1(f) => {
                let mut bytes: c_uint = 0;
                // SAFETY: Caller guarantees `dev` is a valid CUDA device handle and `&mut bytes`
                // is a valid, properly aligned pointer to `unsigned int` (`c_uint`).
                let res = unsafe { f(&mut bytes, dev) };
                (res == CUDA_SUCCESS).then_some(bytes as usize)
            }
        }
    }
}

/// Complete CUDA Driver API discovery + runtime execution function table.
///
/// Exposed publicly with plain function pointer fields so unit tests on non-NVIDIA hosts can
/// inject deterministic mock C-ABI tables without loading `nvcuda.dll` or `libcuda.so.1`.
#[derive(Clone, Copy)]
pub struct CudaRuntimeSymbols {
    // Discovery
    pub cu_init: FnCuInit,
    pub cu_driver_get_version: Option<FnCuDriverGetVersion>,
    pub cu_device_get_count: FnCuDeviceGetCount,
    pub cu_device_get: FnCuDeviceGet,
    pub cu_device_get_name: FnCuDeviceGetName,
    pub cu_device_total_mem: Option<TotalMemFn>,
    // Context management
    pub cu_ctx_create: FnCuCtxCreate,
    pub cu_ctx_destroy: FnCuCtxDestroy,
    pub cu_ctx_set_current: FnCuCtxSetCurrent,
    // Device memory & transfers
    pub cu_mem_alloc: FnCuMemAlloc,
    pub cu_mem_free: FnCuMemFree,
    pub cu_memcpy_htod: FnCuMemcpyHtoD,
    pub cu_memcpy_dtoh: FnCuMemcpyDtoH,
    pub cu_memcpy_dtod: FnCuMemcpyDtoD,
    pub cu_memset_d8: FnCuMemsetD8,
    // Module & kernel launch
    pub cu_module_load_data: FnCuModuleLoadData,
    pub cu_module_unload: FnCuModuleUnload,
    pub cu_module_get_function: FnCuModuleGetFunction,
    pub cu_launch_kernel: FnCuLaunchKernel,
    // Streams & synchronization
    pub cu_stream_create: FnCuStreamCreate,
    pub cu_stream_destroy: FnCuStreamDestroy,
    pub cu_stream_synchronize: FnCuStreamSynchronize,
    pub cu_ctx_synchronize: FnCuCtxSynchronize,
}

impl fmt::Debug for CudaRuntimeSymbols {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaRuntimeSymbols")
            .field("has_driver_version", &self.cu_driver_get_version.is_some())
            .field("has_total_mem", &self.cu_device_total_mem.is_some())
            .finish()
    }
}

/// Optional CUDA Driver API async stream, event, pinned host memory, async transfer, and CUDA
/// Graph function pointers.
///
/// Every entry is optional so older drivers lacking graph or newer stream APIs continue to load
/// cleanly while returning [`FireError::BackendUnavailable`] only if an absent API is called.
#[derive(Clone, Copy, Default)]
pub struct CudaAsyncSymbols {
    // Extended streams
    pub cu_stream_create_with_priority: Option<FnCuStreamCreateWithPriority>,
    pub cu_stream_query: Option<FnCuStreamQuery>,
    pub cu_stream_wait_event: Option<FnCuStreamWaitEvent>,
    // Events
    pub cu_event_create: Option<FnCuEventCreate>,
    pub cu_event_destroy: Option<FnCuEventDestroy>,
    pub cu_event_record: Option<FnCuEventRecord>,
    pub cu_event_synchronize: Option<FnCuEventSynchronize>,
    pub cu_event_query: Option<FnCuEventQuery>,
    pub cu_event_elapsed_time: Option<FnCuEventElapsedTime>,
    // Pinned host memory & async transfers
    pub cu_mem_alloc_host: Option<FnCuMemAllocHost>,
    pub cu_mem_free_host: Option<FnCuMemFreeHost>,
    pub cu_memcpy_htod_async: Option<FnCuMemcpyHtoDAsync>,
    pub cu_memcpy_dtoh_async: Option<FnCuMemcpyDtoHAsync>,
    pub cu_memcpy_dtod_async: Option<FnCuMemcpyDtoDAsync>,
    pub cu_memset_d8_async: Option<FnCuMemsetD8Async>,
    // CUDA Graphs
    pub cu_stream_begin_capture: Option<FnCuStreamBeginCapture>,
    pub cu_stream_end_capture: Option<FnCuStreamEndCapture>,
    pub cu_graph_instantiate_with_flags: Option<FnCuGraphInstantiateWithFlags>,
    pub cu_graph_instantiate_v2: Option<FnCuGraphInstantiateV2>,
    pub cu_graph_launch: Option<FnCuGraphLaunch>,
    pub cu_graph_destroy: Option<FnCuGraphDestroy>,
    pub cu_graph_exec_destroy: Option<FnCuGraphExecDestroy>,
}

impl fmt::Debug for CudaAsyncSymbols {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaAsyncSymbols")
            .field(
                "has_stream_priority",
                &self.cu_stream_create_with_priority.is_some(),
            )
            .field("has_stream_query", &self.cu_stream_query.is_some())
            .field("has_events", &self.cu_event_create.is_some())
            .field(
                "has_pinned_host",
                &(self.cu_mem_alloc_host.is_some() && self.cu_mem_free_host.is_some()),
            )
            .field(
                "has_async_memcpy",
                &(self.cu_memcpy_htod_async.is_some() && self.cu_memcpy_dtoh_async.is_some()),
            )
            .field(
                "has_graphs",
                &(self.cu_stream_begin_capture.is_some()
                    && self.cu_stream_end_capture.is_some()
                    && (self.cu_graph_instantiate_with_flags.is_some()
                        || self.cu_graph_instantiate_v2.is_some())
                    && self.cu_graph_launch.is_some()),
            )
            .finish()
    }
}

/// Owned CUDA Driver API handle keeping the dynamically loaded shared library alive for the
/// lifetime of all function pointers in [`CudaRuntimeSymbols`] and [`CudaAsyncSymbols`].
pub struct LoadedCudaDriver {
    pub symbols: CudaRuntimeSymbols,
    pub async_symbols: CudaAsyncSymbols,
    _lib: Option<Library>,
}

/// Canonical alias for [`LoadedCudaDriver`].
pub type CudaDriver = LoadedCudaDriver;

impl fmt::Debug for LoadedCudaDriver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LoadedCudaDriver")
            .field("dynamic_lib_loaded", &self._lib.is_some())
            .field("symbols", &self.symbols)
            .field("async_symbols", &self.async_symbols)
            .finish()
    }
}

/// Optional cuBLAS function pointer table (`cublasCreate_v2`, `cublasDestroy_v2`,
/// optional `cublasSetStream_v2`, optional `cublasSetWorkspace_v2`, `cublasSgemm_v2`,
/// and optional strided-batched / Tensor Core `GemmEx` entry points).
#[derive(Clone, Copy)]
pub struct CublasSymbols {
    pub cublas_create: FnCublasCreate,
    pub cublas_destroy: FnCublasDestroy,
    pub cublas_set_stream: Option<FnCublasSetStream>,
    pub cublas_set_workspace: Option<FnCublasSetWorkspace>,
    pub cublas_sgemm: FnCublasSgemm,
    pub cublas_sgemm_strided_batched: Option<CublasSgemmStridedBatchedFn>,
    pub cublas_gemm_ex: Option<CublasGemmExFn>,
    pub cublas_gemm_strided_batched_ex: Option<CublasGemmStridedBatchedExFn>,
}

impl fmt::Debug for CublasSymbols {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CublasSymbols")
            .field("has_set_stream", &self.cublas_set_stream.is_some())
            .field("has_set_workspace", &self.cublas_set_workspace.is_some())
            .field(
                "has_sgemm_strided_batched",
                &self.cublas_sgemm_strided_batched.is_some(),
            )
            .field("has_gemm_ex", &self.cublas_gemm_ex.is_some())
            .field(
                "has_gemm_strided_batched_ex",
                &self.cublas_gemm_strided_batched_ex.is_some(),
            )
            .finish()
    }
}

/// Optional cuBLASLt function pointer table for native FP8 Tensor Core GEMM on Ada/Hopper (`sm_89+`).
#[derive(Clone, Copy)]
pub struct CublasLtSymbols {
    pub cublas_lt_create: FnCublasLtCreate,
    pub cublas_lt_destroy: FnCublasLtDestroy,
    pub cublas_lt_matmul_desc_create: FnCublasLtMatmulDescCreate,
    pub cublas_lt_matmul_desc_destroy: FnCublasLtMatmulDescDestroy,
    pub cublas_lt_matmul_desc_set_attribute: FnCublasLtMatmulDescSetAttribute,
    pub cublas_lt_matrix_layout_create: FnCublasLtMatrixLayoutCreate,
    pub cublas_lt_matrix_layout_destroy: FnCublasLtMatrixLayoutDestroy,
    pub cublas_lt_matmul_preference_create: FnCublasLtMatmulPreferenceCreate,
    pub cublas_lt_matmul_preference_destroy: FnCublasLtMatmulPreferenceDestroy,
    pub cublas_lt_matmul_preference_set_attribute: FnCublasLtMatmulPreferenceSetAttribute,
    pub cublas_lt_matmul_algo_get_heuristic: FnCublasLtMatmulAlgoGetHeuristic,
    pub cublas_lt_matmul: FnCublasLtMatmul,
}

impl fmt::Debug for CublasLtSymbols {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CublasLtSymbols")
            .field("loaded", &true)
            .finish()
    }
}

/// Owned cuBLAS (and optional cuBLASLt) shared library handles paired with their function tables.
pub struct LoadedCublas {
    pub symbols: CublasSymbols,
    pub lt_symbols: Option<CublasLtSymbols>,
    _lib: Option<Library>,
    _lt_lib: Option<Library>,
}

impl fmt::Debug for LoadedCublas {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LoadedCublas")
            .field("dynamic_lib_loaded", &self._lib.is_some())
            .field("has_cublas_lt", &self.lt_symbols.is_some())
            .finish()
    }
}

/// Returns platform-standard NVIDIA CUDA Driver API shared library filenames.
pub fn driver_library_candidates() -> &'static [&'static str] {
    #[cfg(target_os = "windows")]
    {
        &["nvcuda.dll"]
    }
    #[cfg(target_os = "linux")]
    {
        &["libcuda.so.1", "libcuda.so"]
    }
    #[cfg(target_os = "macos")]
    {
        &["/usr/local/cuda/lib/libcuda.dylib", "libcuda.dylib"]
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
    {
        &["libcuda.so.1", "libcuda.so"]
    }
}

/// Returns platform-standard NVIDIA cuBLAS shared library filenames.
pub fn cublas_library_candidates() -> &'static [&'static str] {
    #[cfg(target_os = "windows")]
    {
        &["cublas64_12.dll", "cublas64_13.dll", "cublas64_11.dll"]
    }
    #[cfg(target_os = "linux")]
    {
        &[
            "libcublas.so.12",
            "libcublas.so.13",
            "libcublas.so.11",
            "libcublas.so",
        ]
    }
    #[cfg(target_os = "macos")]
    {
        &["libcublas.dylib"]
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
    {
        &["libcublas.so.12", "libcublas.so"]
    }
}

/// Returns platform-standard NVIDIA cuBLASLt shared library filenames.
pub fn cublas_lt_library_candidates() -> &'static [&'static str] {
    #[cfg(target_os = "windows")]
    {
        &[
            "cublasLt64_12.dll",
            "cublasLt64_13.dll",
            "cublasLt64_11.dll",
        ]
    }
    #[cfg(target_os = "linux")]
    {
        &[
            "libcublasLt.so.12",
            "libcublasLt.so.13",
            "libcublasLt.so.11",
            "libcublasLt.so",
        ]
    }
    #[cfg(target_os = "macos")]
    {
        &["libcublasLt.dylib"]
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
    {
        &["libcublasLt.so.12", "libcublasLt.so"]
    }
}

macro_rules! load_sym_opt {
    ($lib:expr, $name:literal, $ty:ty) => {{
        // SAFETY: `$name` is a NUL-terminated C symbol name matching ABI `$ty`.
        // `Option<$ty>` + `lift_option` safely rejects null symbol addresses.
        unsafe { $lib.get::<Option<$ty>>($name) }
            .ok()
            .and_then(libloading::Symbol::lift_option)
            .map(|sym| *sym)
    }};
}

macro_rules! load_sym_req {
    ($lib:expr, $primary:literal, $ty:ty) => {{
        load_sym_opt!($lib, $primary, $ty).ok_or_else(|| {
            FireError::BackendUnavailable(format!(
                "Required CUDA Driver symbol '{}' is missing",
                String::from_utf8_lossy($primary).trim_end_matches('\0')
            ))
        })?
    }};
    ($lib:expr, $primary:literal, $fallback:literal, $ty:ty) => {{
        load_sym_opt!($lib, $primary, $ty)
            .or_else(|| load_sym_opt!($lib, $fallback, $ty))
            .ok_or_else(|| {
                FireError::BackendUnavailable(format!(
                    "Required CUDA Driver symbol '{}'/'{}' is missing",
                    String::from_utf8_lossy($primary).trim_end_matches('\0'),
                    String::from_utf8_lossy($fallback).trim_end_matches('\0')
                ))
            })?
    }};
}

impl LoadedCudaDriver {
    /// Dynamically loads the platform CUDA Driver API shared library using tiered discovery
    /// and resolves all symbols.
    pub fn load() -> FireResult<Self> {
        let Some(loaded) = crate::cuda::lib_discovery::load_cuda_library_tiered(
            driver_library_candidates(),
            None,
            crate::cuda::lib_discovery::CudaCompanionKind::None,
        ) else {
            return Err(FireError::BackendUnavailable(
                "CUDA Driver library (nvcuda.dll / libcuda.so.1) is not available on this host"
                    .into(),
            ));
        };
        Self::from_library(loaded.lib)
    }

    /// Dynamically loads a CUDA Driver shared library from `candidates` and resolves all symbols.
    pub fn load_from_candidates(candidates: &[&str]) -> FireResult<Self> {
        let mut loaded = None;
        for name in candidates {
            // SAFETY: Loading standard CUDA Driver shared library by name; failure returns
            // `BackendUnavailable` cleanly.
            if let Ok(lib) = unsafe { Library::new(name) } {
                loaded = Some(lib);
                break;
            }
        }
        let Some(lib) = loaded else {
            return Err(FireError::BackendUnavailable(
                "CUDA Driver library (nvcuda.dll / libcuda.so.1) is not available on this host"
                    .into(),
            ));
        };

        Self::from_library(lib)
    }

    fn from_library(lib: Library) -> FireResult<Self> {
        let symbols = CudaRuntimeSymbols {
            cu_init: load_sym_req!(lib, b"cuInit\0", FnCuInit),
            cu_driver_get_version: load_sym_opt!(
                lib,
                b"cuDriverGetVersion\0",
                FnCuDriverGetVersion
            ),
            cu_device_get_count: load_sym_req!(lib, b"cuDeviceGetCount\0", FnCuDeviceGetCount),
            cu_device_get: load_sym_req!(lib, b"cuDeviceGet\0", FnCuDeviceGet),
            cu_device_get_name: load_sym_req!(lib, b"cuDeviceGetName\0", FnCuDeviceGetName),
            cu_device_total_mem: load_sym_opt!(lib, b"cuDeviceTotalMem_v2\0", FnCuDeviceTotalMemV2)
                .map(TotalMemFn::V2)
                .or_else(|| {
                    load_sym_opt!(lib, b"cuDeviceTotalMem\0", FnCuDeviceTotalMemV1)
                        .map(TotalMemFn::V1)
                }),
            cu_ctx_create: load_sym_req!(lib, b"cuCtxCreate_v2\0", b"cuCtxCreate\0", FnCuCtxCreate),
            cu_ctx_destroy: load_sym_req!(
                lib,
                b"cuCtxDestroy_v2\0",
                b"cuCtxDestroy\0",
                FnCuCtxDestroy
            ),
            cu_ctx_set_current: load_sym_req!(lib, b"cuCtxSetCurrent\0", FnCuCtxSetCurrent),
            cu_mem_alloc: load_sym_req!(lib, b"cuMemAlloc_v2\0", b"cuMemAlloc\0", FnCuMemAlloc),
            cu_mem_free: load_sym_req!(lib, b"cuMemFree_v2\0", b"cuMemFree\0", FnCuMemFree),
            cu_memcpy_htod: load_sym_req!(
                lib,
                b"cuMemcpyHtoD_v2\0",
                b"cuMemcpyHtoD\0",
                FnCuMemcpyHtoD
            ),
            cu_memcpy_dtoh: load_sym_req!(
                lib,
                b"cuMemcpyDtoH_v2\0",
                b"cuMemcpyDtoH\0",
                FnCuMemcpyDtoH
            ),
            cu_memcpy_dtod: load_sym_req!(
                lib,
                b"cuMemcpyDtoD_v2\0",
                b"cuMemcpyDtoD\0",
                FnCuMemcpyDtoD
            ),
            cu_memset_d8: load_sym_req!(lib, b"cuMemsetD8_v2\0", b"cuMemsetD8\0", FnCuMemsetD8),
            cu_module_load_data: load_sym_req!(lib, b"cuModuleLoadData\0", FnCuModuleLoadData),
            cu_module_unload: load_sym_req!(lib, b"cuModuleUnload\0", FnCuModuleUnload),
            cu_module_get_function: load_sym_req!(
                lib,
                b"cuModuleGetFunction\0",
                FnCuModuleGetFunction
            ),
            cu_launch_kernel: load_sym_req!(lib, b"cuLaunchKernel\0", FnCuLaunchKernel),
            cu_stream_create: load_sym_req!(lib, b"cuStreamCreate\0", FnCuStreamCreate),
            cu_stream_destroy: load_sym_req!(
                lib,
                b"cuStreamDestroy_v2\0",
                b"cuStreamDestroy\0",
                FnCuStreamDestroy
            ),
            cu_stream_synchronize: load_sym_req!(
                lib,
                b"cuStreamSynchronize\0",
                FnCuStreamSynchronize
            ),
            cu_ctx_synchronize: load_sym_req!(lib, b"cuCtxSynchronize\0", FnCuCtxSynchronize),
        };

        let async_symbols = CudaAsyncSymbols {
            cu_stream_create_with_priority: load_sym_opt!(
                lib,
                b"cuStreamCreateWithPriority\0",
                FnCuStreamCreateWithPriority
            ),
            cu_stream_query: load_sym_opt!(lib, b"cuStreamQuery\0", FnCuStreamQuery),
            cu_stream_wait_event: load_sym_opt!(lib, b"cuStreamWaitEvent\0", FnCuStreamWaitEvent),
            cu_event_create: load_sym_opt!(lib, b"cuEventCreate\0", FnCuEventCreate),
            cu_event_destroy: load_sym_opt!(lib, b"cuEventDestroy_v2\0", FnCuEventDestroy)
                .or_else(|| load_sym_opt!(lib, b"cuEventDestroy\0", FnCuEventDestroy)),
            cu_event_record: load_sym_opt!(lib, b"cuEventRecord\0", FnCuEventRecord),
            cu_event_synchronize: load_sym_opt!(lib, b"cuEventSynchronize\0", FnCuEventSynchronize),
            cu_event_query: load_sym_opt!(lib, b"cuEventQuery\0", FnCuEventQuery),
            cu_event_elapsed_time: load_sym_opt!(
                lib,
                b"cuEventElapsedTime\0",
                FnCuEventElapsedTime
            ),
            cu_mem_alloc_host: load_sym_opt!(lib, b"cuMemAllocHost_v2\0", FnCuMemAllocHost)
                .or_else(|| load_sym_opt!(lib, b"cuMemAllocHost\0", FnCuMemAllocHost)),
            cu_mem_free_host: load_sym_opt!(lib, b"cuMemFreeHost\0", FnCuMemFreeHost),
            cu_memcpy_htod_async: load_sym_opt!(
                lib,
                b"cuMemcpyHtoDAsync_v2\0",
                FnCuMemcpyHtoDAsync
            )
            .or_else(|| load_sym_opt!(lib, b"cuMemcpyHtoDAsync\0", FnCuMemcpyHtoDAsync)),
            cu_memcpy_dtoh_async: load_sym_opt!(
                lib,
                b"cuMemcpyDtoHAsync_v2\0",
                FnCuMemcpyDtoHAsync
            )
            .or_else(|| load_sym_opt!(lib, b"cuMemcpyDtoHAsync\0", FnCuMemcpyDtoHAsync)),
            cu_memcpy_dtod_async: load_sym_opt!(
                lib,
                b"cuMemcpyDtoDAsync_v2\0",
                FnCuMemcpyDtoDAsync
            )
            .or_else(|| load_sym_opt!(lib, b"cuMemcpyDtoDAsync\0", FnCuMemcpyDtoDAsync)),
            cu_memset_d8_async: load_sym_opt!(lib, b"cuMemsetD8Async\0", FnCuMemsetD8Async),
            cu_stream_begin_capture: load_sym_opt!(
                lib,
                b"cuStreamBeginCapture_v2\0",
                FnCuStreamBeginCapture
            )
            .or_else(|| load_sym_opt!(lib, b"cuStreamBeginCapture\0", FnCuStreamBeginCapture)),
            cu_stream_end_capture: load_sym_opt!(
                lib,
                b"cuStreamEndCapture\0",
                FnCuStreamEndCapture
            ),
            cu_graph_instantiate_with_flags: load_sym_opt!(
                lib,
                b"cuGraphInstantiateWithFlags\0",
                FnCuGraphInstantiateWithFlags
            ),
            cu_graph_instantiate_v2: load_sym_opt!(
                lib,
                b"cuGraphInstantiate_v2\0",
                FnCuGraphInstantiateV2
            )
            .or_else(|| load_sym_opt!(lib, b"cuGraphInstantiate\0", FnCuGraphInstantiateV2)),
            cu_graph_launch: load_sym_opt!(lib, b"cuGraphLaunch\0", FnCuGraphLaunch),
            cu_graph_destroy: load_sym_opt!(lib, b"cuGraphDestroy\0", FnCuGraphDestroy),
            cu_graph_exec_destroy: load_sym_opt!(
                lib,
                b"cuGraphExecDestroy\0",
                FnCuGraphExecDestroy
            ),
        };

        Ok(Self {
            symbols,
            async_symbols,
            _lib: Some(lib),
        })
    }

    /// Constructs a `LoadedCudaDriver` from an injected function pointer table (for unit tests).
    pub fn from_symbols(symbols: CudaRuntimeSymbols) -> Self {
        Self {
            symbols,
            async_symbols: CudaAsyncSymbols::default(),
            _lib: None,
        }
    }

    /// Constructs a `LoadedCudaDriver` from injected core and optional async/event/graph symbol
    /// tables (for unit tests on non-NVIDIA hosts).
    pub fn from_symbols_with_async(
        symbols: CudaRuntimeSymbols,
        async_symbols: CudaAsyncSymbols,
    ) -> Self {
        Self {
            symbols,
            async_symbols,
            _lib: None,
        }
    }

    /// Returns `true` if this driver was loaded from a live shared library (`nvcuda.dll` /
    /// `libcuda.so.1`) rather than constructed from mock symbols.
    #[inline]
    pub fn is_live_library(&self) -> bool {
        self._lib.is_some()
    }

    /// Creates a CUDA stream via `cuStreamCreate`.
    pub fn stream_create(&self, flags: c_uint) -> FireResult<CUstream> {
        let mut stream: CUstream = ptr::null_mut();
        // SAFETY: `cu_stream_create` is a valid resolved CUDA Driver symbol and `&mut stream` is
        // an aligned output handle slot.
        let res = unsafe { (self.symbols.cu_stream_create)(&mut stream, flags) };
        cu_check(res, "cuStreamCreate")?;
        if stream.is_null() {
            return Err(FireError::BackendError(
                "cuStreamCreate returned null CUstream".into(),
            ));
        }
        Ok(stream)
    }

    /// Creates a CUDA stream with priority via `cuStreamCreateWithPriority`.
    pub fn stream_create_with_priority(
        &self,
        flags: c_uint,
        priority: c_int,
    ) -> FireResult<CUstream> {
        let f = self
            .async_symbols
            .cu_stream_create_with_priority
            .ok_or_else(|| {
                FireError::BackendUnavailable(
                    "CUDA Driver symbol 'cuStreamCreateWithPriority' is not available".into(),
                )
            })?;
        let mut stream: CUstream = ptr::null_mut();
        // SAFETY: `f` is a resolved `cuStreamCreateWithPriority` symbol and `&mut stream` is valid.
        let res = unsafe { f(&mut stream, flags, priority) };
        cu_check(res, "cuStreamCreateWithPriority")?;
        if stream.is_null() {
            return Err(FireError::BackendError(
                "cuStreamCreateWithPriority returned null CUstream".into(),
            ));
        }
        Ok(stream)
    }

    /// Destroys a non-default CUDA stream via `cuStreamDestroy_v2` (no-op for null stream 0).
    ///
    /// # Safety
    /// If non-null, `stream` must be a valid, live `CUstream` created on the currently bound CUDA
    /// context and must not be used again or destroyed twice after this call.
    pub(crate) unsafe fn stream_destroy(&self, stream: CUstream) -> FireResult<()> {
        if stream.is_null() {
            return Ok(());
        }
        // SAFETY: `cu_stream_destroy` is a valid resolved symbol and caller guarantees `stream` is
        // a live non-null handle belonging to the current context.
        let res = unsafe { (self.symbols.cu_stream_destroy)(stream) };
        cu_check(res, "cuStreamDestroy_v2")
    }

    /// Blocks the calling host thread until all prior work on `stream` completes.
    ///
    /// # Safety
    /// `stream` must be null (default stream 0 on the currently bound context) or a valid, live
    /// `CUstream` handle that remains alive for the duration of this call.
    pub(crate) unsafe fn stream_synchronize(&self, stream: CUstream) -> FireResult<()> {
        // SAFETY: `cu_stream_synchronize` is a valid resolved symbol and caller guarantees `stream`
        // is null or a live `CUstream` handle.
        let res = unsafe { (self.symbols.cu_stream_synchronize)(stream) };
        cu_check(res, "cuStreamSynchronize")
    }

    /// Queries whether all prior operations on `stream` have completed (`cuStreamQuery`).
    ///
    /// # Safety
    /// `stream` must be null (default stream 0 on the currently bound context) or a valid, live
    /// `CUstream` handle that remains alive for the duration of this call.
    pub(crate) unsafe fn stream_query(&self, stream: CUstream) -> FireResult<bool> {
        let f = self.async_symbols.cu_stream_query.ok_or_else(|| {
            FireError::BackendUnavailable(
                "CUDA Driver symbol 'cuStreamQuery' is not available".into(),
            )
        })?;
        // SAFETY: `f` is a resolved `cuStreamQuery` symbol and caller guarantees `stream` is null
        // or a live `CUstream` handle.
        let res = unsafe { f(stream) };
        if res == CUDA_SUCCESS {
            Ok(true)
        } else if res == CUDA_ERROR_NOT_READY {
            Ok(false)
        } else {
            cu_check(res, "cuStreamQuery").map(|()| false)
        }
    }

    /// Makes all future work submitted to `stream` wait for `event` (`cuStreamWaitEvent`).
    ///
    /// # Safety
    /// `stream` must be null (default stream 0 on the currently bound context) or a valid, live
    /// `CUstream` handle, and `event` (if non-null) must be a valid, live `CUevent` handle that
    /// remains alive until this call returns.
    pub(crate) unsafe fn stream_wait_event(
        &self,
        stream: CUstream,
        event: CUevent,
        flags: c_uint,
    ) -> FireResult<()> {
        let f = self.async_symbols.cu_stream_wait_event.ok_or_else(|| {
            FireError::BackendUnavailable(
                "CUDA Driver symbol 'cuStreamWaitEvent' is not available".into(),
            )
        })?;
        if event.is_null() {
            return Err(FireError::InvalidArgument(
                "cuStreamWaitEvent received null CUevent".into(),
            ));
        }
        // SAFETY: `f` is a resolved `cuStreamWaitEvent` symbol, `event` is checked non-null, and
        // caller guarantees both handles are valid and live.
        let res = unsafe { f(stream, event, flags) };
        cu_check(res, "cuStreamWaitEvent")
    }

    /// Creates a CUDA event via `cuEventCreate`.
    pub fn event_create(&self, flags: c_uint) -> FireResult<CUevent> {
        let f = self.async_symbols.cu_event_create.ok_or_else(|| {
            FireError::BackendUnavailable(
                "CUDA Driver symbol 'cuEventCreate' is not available".into(),
            )
        })?;
        let mut event: CUevent = ptr::null_mut();
        // SAFETY: `f` is a resolved `cuEventCreate` symbol and `&mut event` is a valid slot.
        let res = unsafe { f(&mut event, flags) };
        cu_check(res, "cuEventCreate")?;
        if event.is_null() {
            return Err(FireError::BackendError(
                "cuEventCreate returned null CUevent".into(),
            ));
        }
        Ok(event)
    }

    /// Destroys a CUDA event via `cuEventDestroy_v2` (no-op for null).
    ///
    /// # Safety
    /// If non-null, `event` must be a valid, live `CUevent` created on this driver and must not be
    /// used again or destroyed twice after this call.
    pub(crate) unsafe fn event_destroy(&self, event: CUevent) -> FireResult<()> {
        if event.is_null() {
            return Ok(());
        }
        let f = self.async_symbols.cu_event_destroy.ok_or_else(|| {
            FireError::BackendUnavailable(
                "CUDA Driver symbol 'cuEventDestroy_v2' is not available".into(),
            )
        })?;
        // SAFETY: `f` is a resolved `cuEventDestroy_v2` symbol and caller guarantees `event` is a
        // valid, live non-null handle.
        let res = unsafe { f(event) };
        cu_check(res, "cuEventDestroy_v2")
    }

    /// Records `event` on `stream` via `cuEventRecord`.
    ///
    /// # Safety
    /// If non-null, `event` must be a valid, live `CUevent` handle, and `stream` must be null
    /// (default stream 0 on the currently bound context) or a valid, live `CUstream` handle
    /// belonging to the same CUDA context as `event`.
    pub(crate) unsafe fn event_record(&self, event: CUevent, stream: CUstream) -> FireResult<()> {
        let f = self.async_symbols.cu_event_record.ok_or_else(|| {
            FireError::BackendUnavailable(
                "CUDA Driver symbol 'cuEventRecord' is not available".into(),
            )
        })?;
        if event.is_null() {
            return Err(FireError::InvalidArgument(
                "cuEventRecord received null CUevent".into(),
            ));
        }
        // SAFETY: `f` is a resolved `cuEventRecord` symbol, `event` is checked non-null, and
        // caller guarantees both handles are valid and live on the bound context.
        let res = unsafe { f(event, stream) };
        cu_check(res, "cuEventRecord")
    }

    /// Blocks the host thread until `event` completes (`cuEventSynchronize`).
    ///
    /// # Safety
    /// If non-null, `event` must be a valid, live `CUevent` handle that remains alive until this
    /// call returns.
    pub(crate) unsafe fn event_synchronize(&self, event: CUevent) -> FireResult<()> {
        let f = self.async_symbols.cu_event_synchronize.ok_or_else(|| {
            FireError::BackendUnavailable(
                "CUDA Driver symbol 'cuEventSynchronize' is not available".into(),
            )
        })?;
        if event.is_null() {
            return Err(FireError::InvalidArgument(
                "cuEventSynchronize received null CUevent".into(),
            ));
        }
        // SAFETY: `f` is a resolved `cuEventSynchronize` symbol and caller guarantees `event` is
        // a valid, live non-null handle.
        let res = unsafe { f(event) };
        cu_check(res, "cuEventSynchronize")
    }

    /// Queries whether `event` has completed (`cuEventQuery`; unrecorded/null returns `true`).
    ///
    /// # Safety
    /// If non-null, `event` must be a valid, live `CUevent` handle that remains alive until this
    /// call returns.
    pub(crate) unsafe fn event_query(&self, event: CUevent) -> FireResult<bool> {
        let f = self.async_symbols.cu_event_query.ok_or_else(|| {
            FireError::BackendUnavailable(
                "CUDA Driver symbol 'cuEventQuery' is not available".into(),
            )
        })?;
        if event.is_null() {
            return Ok(true);
        }
        // SAFETY: `f` is a resolved `cuEventQuery` symbol and caller guarantees `event` is a
        // valid, live non-null handle.
        let res = unsafe { f(event) };
        if res == CUDA_SUCCESS {
            Ok(true)
        } else if res == CUDA_ERROR_NOT_READY {
            Ok(false)
        } else {
            cu_check(res, "cuEventQuery").map(|()| false)
        }
    }

    /// Computes elapsed milliseconds between two recorded timing events (`cuEventElapsedTime`).
    ///
    /// # Safety
    /// If non-null, `start` and `end` must be valid, live `CUevent` handles created on the same
    /// CUDA context that remain alive until this call returns.
    pub(crate) unsafe fn event_elapsed_time(
        &self,
        start: CUevent,
        end: CUevent,
    ) -> FireResult<f32> {
        let f = self.async_symbols.cu_event_elapsed_time.ok_or_else(|| {
            FireError::BackendUnavailable(
                "CUDA Driver symbol 'cuEventElapsedTime' is not available".into(),
            )
        })?;
        if start.is_null() || end.is_null() {
            return Err(FireError::InvalidArgument(
                "cuEventElapsedTime received null CUevent".into(),
            ));
        }
        let mut ms: f32 = 0.0;
        // SAFETY: `f` is a resolved `cuEventElapsedTime` symbol, `&mut ms` is valid, and caller
        // guarantees both non-null event handles are valid and live.
        let res = unsafe { f(&mut ms, start, end) };
        cu_check(res, "cuEventElapsedTime")?;
        Ok(ms)
    }

    /// Allocates `byte_size` bytes of page-locked host memory via `cuMemAllocHost_v2`.
    pub fn mem_alloc_host(&self, byte_size: usize) -> FireResult<*mut c_void> {
        if byte_size == 0 {
            return Ok(ptr::null_mut());
        }
        let f = self.async_symbols.cu_mem_alloc_host.ok_or_else(|| {
            FireError::BackendUnavailable(
                "CUDA Driver symbol 'cuMemAllocHost_v2' is not available".into(),
            )
        })?;
        let mut host_ptr: *mut c_void = ptr::null_mut();
        // SAFETY: `f` is a resolved `cuMemAllocHost_v2` symbol, `&mut host_ptr` is valid, and
        // `byte_size > 0`.
        let res = unsafe { f(&mut host_ptr, byte_size) };
        cu_check(res, "cuMemAllocHost_v2")?;
        if host_ptr.is_null() {
            return Err(FireError::BackendError(
                "cuMemAllocHost_v2 returned null host pointer".into(),
            ));
        }
        Ok(host_ptr)
    }

    /// Frees page-locked host memory allocated by `cuMemAllocHost_v2` via `cuMemFreeHost`.
    ///
    /// # Safety
    /// If non-null, `host_ptr` must have been allocated by `cuMemAllocHost_v2` on this driver,
    /// must have no remaining live host or in-flight GPU DMA references, and must not be freed
    /// more than once.
    pub(crate) unsafe fn mem_free_host(&self, host_ptr: *mut c_void) -> FireResult<()> {
        if host_ptr.is_null() {
            return Ok(());
        }
        let f = self.async_symbols.cu_mem_free_host.ok_or_else(|| {
            FireError::BackendUnavailable(
                "CUDA Driver symbol 'cuMemFreeHost' is not available".into(),
            )
        })?;
        // SAFETY: `f` is a resolved `cuMemFreeHost` symbol and caller guarantees `host_ptr` is a
        // valid, unfreed pointer returned by `cuMemAllocHost_v2`.
        let res = unsafe { f(host_ptr) };
        cu_check(res, "cuMemFreeHost")
    }

    /// Asynchronously copies host bytes to device memory via `cuMemcpyHtoDAsync_v2`.
    ///
    /// # Safety
    /// `dst_device` must be a live CUDA device allocation on the bound context with at least
    /// `src_host.len()` writable bytes, `stream` must be null or a valid live `CUstream`, and the
    /// backing memory of both `src_host` and `dst_device` must remain valid and free of
    /// conflicting mutations until `stream` completes or is synchronized.
    pub(crate) unsafe fn memcpy_htod_async(
        &self,
        dst_device: CUdeviceptr,
        src_host: &[u8],
        stream: CUstream,
    ) -> FireResult<()> {
        if src_host.is_empty() {
            return Ok(());
        }
        let f = self.async_symbols.cu_memcpy_htod_async.ok_or_else(|| {
            FireError::BackendUnavailable(
                "CUDA Driver symbol 'cuMemcpyHtoDAsync_v2' is not available".into(),
            )
        })?;
        if dst_device == 0 {
            return Err(FireError::InvalidArgument(
                "cuMemcpyHtoDAsync_v2 received null device pointer".into(),
            ));
        }
        // SAFETY: `f` is a resolved `cuMemcpyHtoDAsync_v2` symbol, `dst_device` is non-zero, and
        // caller upholds host/device lifetime and `stream` validity invariants across async DMA.
        let res = unsafe { f(dst_device, src_host.as_ptr().cast(), src_host.len(), stream) };
        cu_check(res, "cuMemcpyHtoDAsync_v2")
    }

    /// Asynchronously copies device memory to host bytes via `cuMemcpyDtoHAsync_v2`.
    ///
    /// # Safety
    /// `src_device` must be a live CUDA device allocation on the bound context with at least
    /// `dst_host.len()` readable bytes, `stream` must be null or a valid live `CUstream`, and the
    /// backing memory of both `dst_host` and `src_device` must remain valid and free of
    /// conflicting reads/writes until `stream` completes or is synchronized.
    pub(crate) unsafe fn memcpy_dtoh_async(
        &self,
        dst_host: &mut [u8],
        src_device: CUdeviceptr,
        stream: CUstream,
    ) -> FireResult<()> {
        if dst_host.is_empty() {
            return Ok(());
        }
        let f = self.async_symbols.cu_memcpy_dtoh_async.ok_or_else(|| {
            FireError::BackendUnavailable(
                "CUDA Driver symbol 'cuMemcpyDtoHAsync_v2' is not available".into(),
            )
        })?;
        if src_device == 0 {
            return Err(FireError::InvalidArgument(
                "cuMemcpyDtoHAsync_v2 received null device pointer".into(),
            ));
        }
        // SAFETY: `f` is a resolved `cuMemcpyDtoHAsync_v2` symbol, `src_device` is non-zero, and
        // caller upholds host/device lifetime and `stream` validity invariants across async DMA.
        let res = unsafe {
            f(
                dst_host.as_mut_ptr().cast(),
                src_device,
                dst_host.len(),
                stream,
            )
        };
        cu_check(res, "cuMemcpyDtoHAsync_v2")
    }

    /// Begins CUDA Graph stream capture via `cuStreamBeginCapture_v2`.
    ///
    /// # Safety
    /// `stream` must be a valid, live non-default `CUstream` handle on the currently bound CUDA
    /// context and must remain alive until capture ends.
    pub(crate) unsafe fn stream_begin_capture(
        &self,
        stream: CUstream,
        mode: CuStreamCaptureMode,
    ) -> FireResult<()> {
        let f = self.async_symbols.cu_stream_begin_capture.ok_or_else(|| {
            FireError::BackendUnavailable(
                "CUDA Driver symbol 'cuStreamBeginCapture_v2' is not available".into(),
            )
        })?;
        // SAFETY: `f` is a resolved `cuStreamBeginCapture_v2` symbol and caller guarantees `stream`
        // is a valid live `CUstream` handle on the bound context.
        let res = unsafe { f(stream, mode) };
        cu_check(res, "cuStreamBeginCapture_v2")
    }

    /// Ends CUDA Graph stream capture via `cuStreamEndCapture` and returns the captured `CUgraph`.
    ///
    /// # Safety
    /// `stream` must be a valid, live `CUstream` handle currently in capture mode on the bound
    /// CUDA context.
    pub(crate) unsafe fn stream_end_capture(&self, stream: CUstream) -> FireResult<CUgraph> {
        let f = self.async_symbols.cu_stream_end_capture.ok_or_else(|| {
            FireError::BackendUnavailable(
                "CUDA Driver symbol 'cuStreamEndCapture' is not available".into(),
            )
        })?;
        let mut graph: CUgraph = ptr::null_mut();
        // SAFETY: `f` is a resolved `cuStreamEndCapture` symbol, `&mut graph` is valid, and caller
        // guarantees `stream` is a live capturing `CUstream`.
        let res = unsafe { f(stream, &mut graph) };
        cu_check(res, "cuStreamEndCapture")?;
        if graph.is_null() {
            return Err(FireError::BackendError(
                "cuStreamEndCapture returned null CUgraph".into(),
            ));
        }
        Ok(graph)
    }

    /// Instantiates a captured `CUgraph` into a launchable `CUgraphExec`, preferring
    /// `cuGraphInstantiateWithFlags` and falling back to `cuGraphInstantiate_v2`.
    ///
    /// # Safety
    /// If non-null, `graph` must be a valid, live `CUgraph` handle created on this driver that
    /// remains alive until this call returns.
    pub(crate) unsafe fn graph_instantiate(
        &self,
        graph: CUgraph,
        flags: u64,
    ) -> FireResult<CUgraphExec> {
        if graph.is_null() {
            return Err(FireError::InvalidArgument(
                "cuGraphInstantiate received null CUgraph".into(),
            ));
        }
        if let Some(f) = self.async_symbols.cu_graph_instantiate_with_flags {
            let mut exec: CUgraphExec = ptr::null_mut();
            // SAFETY: `f` is a resolved `cuGraphInstantiateWithFlags` symbol, `graph` is checked
            // non-null and guaranteed valid by caller, and `&mut exec` is a valid output slot.
            let res = unsafe { f(&mut exec, graph, flags) };
            cu_check(res, "cuGraphInstantiateWithFlags")?;
            if exec.is_null() {
                return Err(FireError::BackendError(
                    "cuGraphInstantiateWithFlags returned null CUgraphExec".into(),
                ));
            }
            return Ok(exec);
        }
        if let Some(f) = self.async_symbols.cu_graph_instantiate_v2 {
            let mut exec: CUgraphExec = ptr::null_mut();
            // SAFETY: `f` is a resolved `cuGraphInstantiate_v2` symbol, `graph` is checked
            // non-null and guaranteed valid by caller, `&mut exec` is valid, and error-node/log
            // pointers may be null.
            let res = unsafe { f(&mut exec, graph, ptr::null_mut(), ptr::null_mut(), 0) };
            cu_check(res, "cuGraphInstantiate_v2")?;
            if exec.is_null() {
                return Err(FireError::BackendError(
                    "cuGraphInstantiate_v2 returned null CUgraphExec".into(),
                ));
            }
            return Ok(exec);
        }
        Err(FireError::BackendUnavailable(
            "CUDA Driver symbol 'cuGraphInstantiateWithFlags'/'cuGraphInstantiate_v2' is not available"
                .into(),
        ))
    }

    /// Launches an instantiated `CUgraphExec` on `stream` via `cuGraphLaunch`.
    ///
    /// # Safety
    /// If non-null, `graph_exec` must be a valid, live `CUgraphExec` handle on the bound context,
    /// `stream` must be null or a valid live `CUstream`, and all device memory referenced by the
    /// captured graph must remain valid until execution on `stream` completes.
    pub(crate) unsafe fn graph_launch(
        &self,
        graph_exec: CUgraphExec,
        stream: CUstream,
    ) -> FireResult<()> {
        let f = self.async_symbols.cu_graph_launch.ok_or_else(|| {
            FireError::BackendUnavailable(
                "CUDA Driver symbol 'cuGraphLaunch' is not available".into(),
            )
        })?;
        if graph_exec.is_null() {
            return Err(FireError::InvalidArgument(
                "cuGraphLaunch received null CUgraphExec".into(),
            ));
        }
        // SAFETY: `f` is a resolved `cuGraphLaunch` symbol, `graph_exec` is checked non-null, and
        // caller guarantees both handles and captured resource lifetimes are valid.
        let res = unsafe { f(graph_exec, stream) };
        cu_check(res, "cuGraphLaunch")
    }

    /// Destroys a captured `CUgraph` via `cuGraphDestroy` (no-op for null).
    ///
    /// # Safety
    /// If non-null, `graph` must be a valid, live `CUgraph` created on this driver and must not be
    /// used again or destroyed twice after this call.
    pub(crate) unsafe fn graph_destroy(&self, graph: CUgraph) -> FireResult<()> {
        if graph.is_null() {
            return Ok(());
        }
        let f = self.async_symbols.cu_graph_destroy.ok_or_else(|| {
            FireError::BackendUnavailable(
                "CUDA Driver symbol 'cuGraphDestroy' is not available".into(),
            )
        })?;
        // SAFETY: `f` is a resolved `cuGraphDestroy` symbol and caller guarantees `graph` is a
        // valid, live non-null handle.
        let res = unsafe { f(graph) };
        cu_check(res, "cuGraphDestroy")
    }

    /// Destroys an instantiated `CUgraphExec` via `cuGraphExecDestroy` (no-op for null).
    ///
    /// # Safety
    /// If non-null, `graph_exec` must be a valid, live `CUgraphExec` created on this driver and
    /// must not be used again or destroyed twice after this call.
    pub(crate) unsafe fn graph_exec_destroy(&self, graph_exec: CUgraphExec) -> FireResult<()> {
        if graph_exec.is_null() {
            return Ok(());
        }
        let f = self.async_symbols.cu_graph_exec_destroy.ok_or_else(|| {
            FireError::BackendUnavailable(
                "CUDA Driver symbol 'cuGraphExecDestroy' is not available".into(),
            )
        })?;
        // SAFETY: `f` is a resolved `cuGraphExecDestroy` symbol and caller guarantees `graph_exec`
        // is a valid, live non-null handle.
        let res = unsafe { f(graph_exec) };
        cu_check(res, "cuGraphExecDestroy")
    }
}

impl LoadedCublas {
    /// Attempts to dynamically load cuBLAS (`cublas64_12.dll` / `libcublas.so.12`).
    pub fn try_load() -> Option<Self> {
        Self::try_load_with_major(None)
    }

    /// Attempts to dynamically load cuBLAS using tiered discovery, preferring `preferred_major`
    /// when provided and loading a matching `libcublasLt` companion when available.
    pub fn try_load_with_major(preferred_major: Option<u32>) -> Option<Self> {
        let loaded = crate::cuda::lib_discovery::load_cuda_library_tiered(
            cublas_library_candidates(),
            preferred_major,
            crate::cuda::lib_discovery::CudaCompanionKind::CublasLt,
        )?;
        let lt_lib = loaded.companion.or_else(|| {
            let maj = loaded.detected_major;
            let filtered: Vec<&str> = cublas_lt_library_candidates()
                .iter()
                .copied()
                .filter(|c| match maj {
                    Some(m) => {
                        let cm = crate::cuda::lib_discovery::detect_cuda_major(c);
                        cm == Some(m) || cm.is_none()
                    }
                    None => true,
                })
                .collect();
            crate::cuda::lib_discovery::load_cuda_library_tiered(
                &filtered,
                maj.or(preferred_major),
                crate::cuda::lib_discovery::CudaCompanionKind::None,
            )
            .filter(|lt| !maj.is_some_and(|m| lt.detected_major.is_some_and(|lm| lm != m)))
            .map(|lt| lt.lib)
        });
        Self::from_libraries(loaded.lib, lt_lib)
    }

    /// Attempts to dynamically load cuBLAS from `candidates` and resolve required symbols.
    pub fn try_load_from_candidates(candidates: &[&str]) -> Option<Self> {
        let mut loaded = None;
        for name in candidates {
            // SAFETY: Loading optional NVIDIA cuBLAS shared library by standard filename.
            if let Ok(lib) = unsafe { Library::new(name) } {
                loaded = Some(lib);
                break;
            }
        }
        let lib = loaded?;
        Self::from_libraries(lib, None)
    }

    fn load_lt_symbols(lib: &Library) -> Option<CublasLtSymbols> {
        Some(CublasLtSymbols {
            cublas_lt_create: load_sym_opt!(lib, b"cublasLtCreate\0", FnCublasLtCreate)?,
            cublas_lt_destroy: load_sym_opt!(lib, b"cublasLtDestroy\0", FnCublasLtDestroy)?,
            cublas_lt_matmul_desc_create: load_sym_opt!(
                lib,
                b"cublasLtMatmulDescCreate\0",
                FnCublasLtMatmulDescCreate
            )?,
            cublas_lt_matmul_desc_destroy: load_sym_opt!(
                lib,
                b"cublasLtMatmulDescDestroy\0",
                FnCublasLtMatmulDescDestroy
            )?,
            cublas_lt_matmul_desc_set_attribute: load_sym_opt!(
                lib,
                b"cublasLtMatmulDescSetAttribute\0",
                FnCublasLtMatmulDescSetAttribute
            )?,
            cublas_lt_matrix_layout_create: load_sym_opt!(
                lib,
                b"cublasLtMatrixLayoutCreate\0",
                FnCublasLtMatrixLayoutCreate
            )?,
            cublas_lt_matrix_layout_destroy: load_sym_opt!(
                lib,
                b"cublasLtMatrixLayoutDestroy\0",
                FnCublasLtMatrixLayoutDestroy
            )?,
            cublas_lt_matmul_preference_create: load_sym_opt!(
                lib,
                b"cublasLtMatmulPreferenceCreate\0",
                FnCublasLtMatmulPreferenceCreate
            )?,
            cublas_lt_matmul_preference_destroy: load_sym_opt!(
                lib,
                b"cublasLtMatmulPreferenceDestroy\0",
                FnCublasLtMatmulPreferenceDestroy
            )?,
            cublas_lt_matmul_preference_set_attribute: load_sym_opt!(
                lib,
                b"cublasLtMatmulPreferenceSetAttribute\0",
                FnCublasLtMatmulPreferenceSetAttribute
            )?,
            cublas_lt_matmul_algo_get_heuristic: load_sym_opt!(
                lib,
                b"cublasLtMatmulAlgoGetHeuristic\0",
                FnCublasLtMatmulAlgoGetHeuristic
            )?,
            cublas_lt_matmul: load_sym_opt!(lib, b"cublasLtMatmul\0", FnCublasLtMatmul)?,
        })
    }

    fn from_libraries(lib: Library, lt_lib: Option<Library>) -> Option<Self> {
        let cublas_create = load_sym_opt!(lib, b"cublasCreate_v2\0", FnCublasCreate)?;
        let cublas_destroy = load_sym_opt!(lib, b"cublasDestroy_v2\0", FnCublasDestroy)?;
        let cublas_set_stream = load_sym_opt!(lib, b"cublasSetStream_v2\0", FnCublasSetStream);
        let cublas_set_workspace =
            load_sym_opt!(lib, b"cublasSetWorkspace_v2\0", FnCublasSetWorkspace);
        let cublas_sgemm = load_sym_opt!(lib, b"cublasSgemm_v2\0", FnCublasSgemm)?;
        let cublas_sgemm_strided_batched = load_sym_opt!(
            lib,
            b"cublasSgemmStridedBatched\0",
            CublasSgemmStridedBatchedFn
        );
        let cublas_gemm_ex = load_sym_opt!(lib, b"cublasGemmEx\0", CublasGemmExFn);
        let cublas_gemm_strided_batched_ex = load_sym_opt!(
            lib,
            b"cublasGemmStridedBatchedEx\0",
            CublasGemmStridedBatchedExFn
        );
        let lt_symbols = lt_lib.as_ref().and_then(Self::load_lt_symbols);
        Some(Self {
            symbols: CublasSymbols {
                cublas_create,
                cublas_destroy,
                cublas_set_stream,
                cublas_set_workspace,
                cublas_sgemm,
                cublas_sgemm_strided_batched,
                cublas_gemm_ex,
                cublas_gemm_strided_batched_ex,
            },
            lt_symbols,
            _lib: Some(lib),
            _lt_lib: lt_lib,
        })
    }

    /// Constructs a `LoadedCublas` from an injected function pointer table (for unit tests).
    pub fn from_symbols(symbols: CublasSymbols) -> Self {
        Self {
            symbols,
            lt_symbols: None,
            _lib: None,
            _lt_lib: None,
        }
    }

    /// Constructs a `LoadedCublas` from injected cuBLAS and cuBLASLt symbol tables (for unit tests).
    pub fn from_symbols_with_lt(
        symbols: CublasSymbols,
        lt_symbols: impl Into<Option<CublasLtSymbols>>,
    ) -> Self {
        Self {
            symbols,
            lt_symbols: lt_symbols.into(),
            _lib: None,
            _lt_lib: None,
        }
    }
}

/// Converts a CUDA Driver API `CUresult` into `FireResult<()>`.
#[inline]
pub fn cu_check(res: CuResult, op: &str) -> FireResult<()> {
    if res == CUDA_SUCCESS {
        Ok(())
    } else if res == CUDA_ERROR_NO_DEVICE || res == CUDA_ERROR_NOT_INITIALIZED {
        Err(FireError::BackendUnavailable(format!(
            "CUDA Driver '{op}' unavailable (CUresult {res})"
        )))
    } else {
        Err(FireError::BackendError(format!(
            "CUDA Driver '{op}' failed with CUresult {res}"
        )))
    }
}

/// Converts a cuBLAS `cublasStatus_t` into `FireResult<()>`.
#[inline]
pub fn cublas_check(res: CublasStatus, op: &str) -> FireResult<()> {
    if res == CUBLAS_STATUS_SUCCESS {
        Ok(())
    } else {
        Err(FireError::BackendError(format!(
            "cuBLAS '{op}' failed with cublasStatus_t {res}"
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static MOCK_CUBLAS_CREATE_CALLS: AtomicUsize = AtomicUsize::new(0);
    static MOCK_CUBLAS_SET_STREAM_CALLS: AtomicUsize = AtomicUsize::new(0);
    static MOCK_CUBLAS_SGEMM_CALLS: AtomicUsize = AtomicUsize::new(0);
    static MOCK_CUBLAS_DESTROY_CALLS: AtomicUsize = AtomicUsize::new(0);

    unsafe extern "system" fn mock_cublas_create(handle: *mut CublasHandle) -> CublasStatus {
        if handle.is_null() {
            return 1;
        }
        MOCK_CUBLAS_CREATE_CALLS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: Checked non-null; test caller passes a valid mutable `CublasHandle` slot.
        unsafe { *handle = 0x1234usize as CublasHandle };
        CUBLAS_STATUS_SUCCESS
    }

    unsafe extern "system" fn mock_cublas_destroy(handle: CublasHandle) -> CublasStatus {
        if handle.is_null() {
            return 1;
        }
        MOCK_CUBLAS_DESTROY_CALLS.fetch_add(1, Ordering::Relaxed);
        CUBLAS_STATUS_SUCCESS
    }

    unsafe extern "system" fn mock_cublas_set_stream(
        handle: CublasHandle,
        _stream: CuStream,
    ) -> CublasStatus {
        if handle.is_null() {
            return 1;
        }
        MOCK_CUBLAS_SET_STREAM_CALLS.fetch_add(1, Ordering::Relaxed);
        CUBLAS_STATUS_SUCCESS
    }

    unsafe extern "system" fn mock_cublas_sgemm(
        handle: CublasHandle,
        _transa: CublasOperation,
        _transb: CublasOperation,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: *const f32,
        _a: *const f32,
        _lda: c_int,
        _b: *const f32,
        _ldb: c_int,
        beta: *const f32,
        _c: *mut f32,
        _ldc: c_int,
    ) -> CublasStatus {
        if handle.is_null() || alpha.is_null() || beta.is_null() || m <= 0 || n <= 0 || k <= 0 {
            return 7;
        }
        MOCK_CUBLAS_SGEMM_CALLS.fetch_add(1, Ordering::Relaxed);
        CUBLAS_STATUS_SUCCESS
    }

    #[test]
    fn missing_driver_and_cublas_candidates_return_clean_unavailable() {
        let drv = LoadedCudaDriver::load_from_candidates(&[
            "__fire_missing_nvcuda_0__.dll",
            "__fire_missing_libcuda_1__.so.1",
        ]);
        assert!(matches!(drv, Err(FireError::BackendUnavailable(_))));

        let cublas = LoadedCublas::try_load_from_candidates(&[
            "__fire_missing_cublas_0__.dll",
            "__fire_missing_libcublas_1__.so.12",
        ]);
        assert!(cublas.is_none());
    }

    #[test]
    fn cu_check_and_cublas_check_map_error_codes() {
        assert!(cu_check(CUDA_SUCCESS, "cuInit").is_ok());
        assert!(matches!(
            cu_check(CUDA_ERROR_NO_DEVICE, "cuDeviceGetCount"),
            Err(FireError::BackendUnavailable(_))
        ));
        assert!(matches!(
            cu_check(CUDA_ERROR_NOT_INITIALIZED, "cuCtxCreate"),
            Err(FireError::BackendUnavailable(_))
        ));
        assert!(matches!(
            cu_check(2, "cuMemAlloc_v2"),
            Err(FireError::BackendError(_))
        ));

        assert!(cublas_check(CUBLAS_STATUS_SUCCESS, "cublasSgemm_v2").is_ok());
        assert!(matches!(
            cublas_check(7, "cublasSgemm_v2"),
            Err(FireError::BackendError(_))
        ));
    }

    #[test]
    fn injectable_mock_cublas_symbols_roundtrip() {
        let before_create = MOCK_CUBLAS_CREATE_CALLS.load(Ordering::Relaxed);
        let before_set_stream = MOCK_CUBLAS_SET_STREAM_CALLS.load(Ordering::Relaxed);
        let before_sgemm = MOCK_CUBLAS_SGEMM_CALLS.load(Ordering::Relaxed);
        let before_destroy = MOCK_CUBLAS_DESTROY_CALLS.load(Ordering::Relaxed);

        let cublas = LoadedCublas::from_symbols(CublasSymbols {
            cublas_create: mock_cublas_create,
            cublas_destroy: mock_cublas_destroy,
            cublas_set_stream: Some(mock_cublas_set_stream),
            cublas_set_workspace: None,
            cublas_sgemm: mock_cublas_sgemm,
            cublas_sgemm_strided_batched: None,
            cublas_gemm_ex: None,
            cublas_gemm_strided_batched_ex: None,
        });

        let mut handle: CublasHandle = std::ptr::null_mut();
        // SAFETY: Mock cuBLAS symbols are valid local functions matching C ABI.
        let st_create = unsafe { (cublas.symbols.cublas_create)(&mut handle) };
        assert!(cublas_check(st_create, "cublasCreate_v2").is_ok());
        assert!(!handle.is_null());

        if let Some(set_stream) = cublas.symbols.cublas_set_stream {
            // SAFETY: Valid mock handle returned by `mock_cublas_create`.
            let st_stream = unsafe { set_stream(handle, 0x5678usize as CuStream) };
            assert!(cublas_check(st_stream, "cublasSetStream_v2").is_ok());
        }

        let alpha = 1.0f32;
        let beta = 0.0f32;
        // SAFETY: Valid mock handle and host scalar pointers.
        let st_gemm = unsafe {
            (cublas.symbols.cublas_sgemm)(
                handle,
                CUBLAS_OP_N,
                CUBLAS_OP_N,
                4,
                4,
                4,
                &alpha,
                std::ptr::null(),
                4,
                std::ptr::null(),
                4,
                &beta,
                std::ptr::null_mut(),
                4,
            )
        };
        assert!(cublas_check(st_gemm, "cublasSgemm_v2").is_ok());

        // SAFETY: Valid mock handle returned by `mock_cublas_create`.
        let st_destroy = unsafe { (cublas.symbols.cublas_destroy)(handle) };
        assert!(cublas_check(st_destroy, "cublasDestroy_v2").is_ok());

        assert_eq!(
            MOCK_CUBLAS_CREATE_CALLS.load(Ordering::Relaxed),
            before_create + 1
        );
        assert_eq!(
            MOCK_CUBLAS_SET_STREAM_CALLS.load(Ordering::Relaxed),
            before_set_stream + 1
        );
        assert_eq!(
            MOCK_CUBLAS_SGEMM_CALLS.load(Ordering::Relaxed),
            before_sgemm + 1
        );
        assert_eq!(
            MOCK_CUBLAS_DESTROY_CALLS.load(Ordering::Relaxed),
            before_destroy + 1
        );
    }

    #[test]
    fn cuda_driver_optional_async_wrappers_handle_absent_and_present_symbols() {
        use crate::cuda::pool::mock_vram::{
            mock_async_symbols, mock_driver, mock_driver_with_async, mock_runtime_symbols,
            EVENT_CREATE_CALLS, EVENT_DESTROY_CALLS, EVENT_ELAPSED_CALLS, GRAPH_BEGIN_CALLS,
            GRAPH_DESTROY_CALLS, GRAPH_END_CALLS, GRAPH_EXEC_DESTROY_CALLS,
            GRAPH_INSTANTIATE_CALLS, GRAPH_INSTANTIATE_V2_CALLS, GRAPH_LAUNCH_CALLS,
            MOCK_ASYNC_TEST_LOCK, PINNED_ALLOC_CALLS, PINNED_FREE_CALLS,
            STREAM_PRIORITY_CREATE_CALLS,
        };

        let _test_guard = MOCK_ASYNC_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());

        // 1) Driver with no optional async symbols returns BackendUnavailable cleanly.
        let basic = mock_driver();
        assert!(!basic.is_live_library());
        assert!(matches!(
            basic.stream_create_with_priority(CU_STREAM_NON_BLOCKING, -1),
            Err(FireError::BackendUnavailable(_))
        ));
        // SAFETY: `basic` has `cu_stream_query = None`, so the handle is never dereferenced.
        assert!(matches!(
            unsafe { basic.stream_query(0x100usize as CUstream) },
            Err(FireError::BackendUnavailable(_))
        ));
        assert!(matches!(
            basic.event_create(CU_EVENT_DEFAULT),
            Err(FireError::BackendUnavailable(_))
        ));
        assert!(matches!(
            basic.mem_alloc_host(64),
            Err(FireError::BackendUnavailable(_))
        ));
        // SAFETY: `basic` has `cu_stream_begin_capture = None`, so the handle is never dereferenced.
        assert!(matches!(
            unsafe {
                basic.stream_begin_capture(0x100usize as CUstream, CU_STREAM_CAPTURE_MODE_GLOBAL)
            },
            Err(FireError::BackendUnavailable(_))
        ));
        // SAFETY: `basic` has no graph-instantiate symbol, so the handle is never dereferenced.
        assert!(matches!(
            unsafe { basic.graph_instantiate(0x200usize as CUgraph, 0) },
            Err(FireError::BackendUnavailable(_))
        ));

        // 2) Driver with all async/event/pinned/graph symbols succeeds end-to-end.
        let drv = mock_driver_with_async();
        let prio_before = STREAM_PRIORITY_CREATE_CALLS.load(Ordering::Relaxed);
        let ev_c_before = EVENT_CREATE_CALLS.load(Ordering::Relaxed);
        let ev_d_before = EVENT_DESTROY_CALLS.load(Ordering::Relaxed);
        let ev_e_before = EVENT_ELAPSED_CALLS.load(Ordering::Relaxed);
        let pin_a_before = PINNED_ALLOC_CALLS.load(Ordering::Relaxed);
        let pin_f_before = PINNED_FREE_CALLS.load(Ordering::Relaxed);
        let gb_before = GRAPH_BEGIN_CALLS.load(Ordering::Relaxed);
        let ge_before = GRAPH_END_CALLS.load(Ordering::Relaxed);
        let gi_before = GRAPH_INSTANTIATE_CALLS.load(Ordering::Relaxed);
        let gl_before = GRAPH_LAUNCH_CALLS.load(Ordering::Relaxed);
        let gd_before = GRAPH_DESTROY_CALLS.load(Ordering::Relaxed);
        let ged_before = GRAPH_EXEC_DESTROY_CALLS.load(Ordering::Relaxed);

        let st = drv
            .stream_create_with_priority(CU_STREAM_NON_BLOCKING, -1)
            .expect("stream_create_with_priority");
        // SAFETY: `st` was freshly created by `drv.stream_create_with_priority` and is live.
        assert!(unsafe { drv.stream_query(st) }.expect("stream_query"));
        // SAFETY: `st` is a live mock `CUstream` created on `drv`.
        unsafe { drv.stream_synchronize(st) }.expect("stream_synchronize");

        let e1 = drv.event_create(CU_EVENT_DEFAULT).expect("event_create 1");
        let e2 = drv.event_create(CU_EVENT_DEFAULT).expect("event_create 2");
        // SAFETY: `e1`, `e2`, and `st` are live mock handles created on `drv`.
        unsafe {
            drv.event_record(e1, st).expect("event_record 1");
            drv.stream_wait_event(st, e1, 0).expect("stream_wait_event");
            drv.event_record(e2, st).expect("event_record 2");
            drv.event_synchronize(e2).expect("event_synchronize");
            assert!(drv.event_query(e2).expect("event_query"));
            let elapsed = drv.event_elapsed_time(e1, e2).expect("event_elapsed_time");
            assert!((elapsed - 1.25).abs() < 1e-6);
            drv.event_destroy(e1).expect("event_destroy 1");
            drv.event_destroy(e2).expect("event_destroy 2");
        }

        let host_ptr = drv.mem_alloc_host(256).expect("mem_alloc_host");
        assert!(!host_ptr.is_null());
        // SAFETY: `host_ptr` was allocated by `drv.mem_alloc_host` and is freed once here.
        unsafe { drv.mem_free_host(host_ptr) }.expect("mem_free_host");

        // SAFETY: `st` is a live mock stream and `g`/`gexec` are produced and destroyed in order.
        unsafe {
            drv.stream_begin_capture(st, CU_STREAM_CAPTURE_MODE_GLOBAL)
                .expect("stream_begin_capture");
            let g = drv.stream_end_capture(st).expect("stream_end_capture");
            let gexec = drv.graph_instantiate(g, 0).expect("graph_instantiate");
            drv.graph_launch(gexec, st).expect("graph_launch");
            drv.graph_exec_destroy(gexec).expect("graph_exec_destroy");
            drv.graph_destroy(g).expect("graph_destroy");
            drv.stream_destroy(st).expect("stream_destroy");
        }

        assert_eq!(
            STREAM_PRIORITY_CREATE_CALLS.load(Ordering::Relaxed),
            prio_before + 1
        );
        assert_eq!(EVENT_CREATE_CALLS.load(Ordering::Relaxed), ev_c_before + 2);
        assert_eq!(EVENT_DESTROY_CALLS.load(Ordering::Relaxed), ev_d_before + 2);
        assert_eq!(EVENT_ELAPSED_CALLS.load(Ordering::Relaxed), ev_e_before + 1);
        assert_eq!(PINNED_ALLOC_CALLS.load(Ordering::Relaxed), pin_a_before + 1);
        assert_eq!(PINNED_FREE_CALLS.load(Ordering::Relaxed), pin_f_before + 1);
        assert_eq!(GRAPH_BEGIN_CALLS.load(Ordering::Relaxed), gb_before + 1);
        assert_eq!(GRAPH_END_CALLS.load(Ordering::Relaxed), ge_before + 1);
        assert_eq!(
            GRAPH_INSTANTIATE_CALLS.load(Ordering::Relaxed),
            gi_before + 1
        );
        assert_eq!(GRAPH_LAUNCH_CALLS.load(Ordering::Relaxed), gl_before + 1);
        assert_eq!(GRAPH_DESTROY_CALLS.load(Ordering::Relaxed), gd_before + 1);
        assert_eq!(
            GRAPH_EXEC_DESTROY_CALLS.load(Ordering::Relaxed),
            ged_before + 1
        );

        // 3) Fallback to cuGraphInstantiate_v2 when cuGraphInstantiateWithFlags is absent,
        //    and CUDA_ERROR_NOT_READY -> Ok(false) on stream_query/event_query.
        unsafe extern "system" fn mock_not_ready_stream(_s: CUstream) -> CuResult {
            CUDA_ERROR_NOT_READY
        }
        unsafe extern "system" fn mock_not_ready_event(_e: CUevent) -> CuResult {
            CUDA_ERROR_NOT_READY
        }

        let mut legacy_async = mock_async_symbols();
        legacy_async.cu_graph_instantiate_with_flags = None;
        legacy_async.cu_stream_query = Some(mock_not_ready_stream);
        legacy_async.cu_event_query = Some(mock_not_ready_event);
        let legacy_drv =
            LoadedCudaDriver::from_symbols_with_async(mock_runtime_symbols(), legacy_async);

        let v2_before = GRAPH_INSTANTIATE_V2_CALLS.load(Ordering::Relaxed);
        // SAFETY: `legacy_drv` uses mock symbols that inspect handle nullness without dereferencing.
        let g_exec_v2 = unsafe { legacy_drv.graph_instantiate(0x3333usize as CUgraph, 0) }
            .expect("v2 graph instantiate fallback");
        assert!(!g_exec_v2.is_null());
        assert_eq!(
            GRAPH_INSTANTIATE_V2_CALLS.load(Ordering::Relaxed),
            v2_before + 1
        );
        // SAFETY: `legacy_drv` uses mock `mock_not_ready_stream` which does not dereference handle.
        assert!(!unsafe { legacy_drv.stream_query(0x100usize as CUstream) }
            .expect("not-ready stream query"));
        // SAFETY: `legacy_drv` uses mock `mock_not_ready_event` which does not dereference handle.
        assert!(!unsafe { legacy_drv.event_query(0x200usize as CUevent) }
            .expect("not-ready event query"));
    }

    #[test]
    fn cublas_lt_abi_layout_constants_and_mock_symbols() {
        assert_eq!(std::mem::size_of::<CublasLtMatmulAlgo>(), 64);
        assert_eq!(std::mem::align_of::<CublasLtMatmulAlgo>(), 8);
        #[cfg(target_pointer_width = "64")]
        assert_eq!(std::mem::size_of::<CublasLtMatmulHeuristicResult>(), 96);
        assert_eq!(std::mem::align_of::<CublasLtMatmulHeuristicResult>(), 8);

        assert_eq!(CUDA_R_8F_E4M3, 28);
        assert_eq!(CUDA_R_8F_E5M2, 29);
        assert_eq!(CUBLASLT_MATMUL_DESC_TRANSA, 3);
        assert_eq!(CUBLASLT_MATMUL_DESC_TRANSB, 4);
        assert_eq!(CUBLASLT_MATMUL_DESC_EPILOGUE, 7);
        assert_eq!(CUBLASLT_MATMUL_DESC_BIAS_POINTER, 8);
        assert_eq!(CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, 17);
        assert_eq!(CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, 18);
        assert_eq!(CUBLASLT_MATMUL_DESC_FAST_ACCUM, 25);
        assert_eq!(CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, 26);
        assert_eq!(CUBLASLT_EPILOGUE_DEFAULT, 1);
        assert_eq!(CUBLASLT_EPILOGUE_BIAS, 4);
        assert_eq!(CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, 1);
        assert!(!cublas_lt_library_candidates().is_empty());

        unsafe extern "system" fn lt_create(h: *mut CublasLtHandle) -> CublasStatus {
            if h.is_null() {
                return 1;
            }
            // SAFETY: Checked non-null local test slot.
            unsafe { *h = 0x4321usize as CublasLtHandle };
            CUBLAS_STATUS_SUCCESS
        }
        unsafe extern "system" fn lt_destroy(_: CublasLtHandle) -> CublasStatus {
            CUBLAS_STATUS_SUCCESS
        }
        unsafe extern "system" fn lt_desc_new(
            _: *mut CublasLtMatmulDesc,
            _: c_int,
            _: c_int,
        ) -> CublasStatus {
            CUBLAS_STATUS_SUCCESS
        }
        unsafe extern "system" fn lt_desc_attr(
            _: CublasLtMatmulDesc,
            _: c_int,
            _: *const c_void,
            _: usize,
        ) -> CublasStatus {
            CUBLAS_STATUS_SUCCESS
        }
        unsafe extern "system" fn lt_layout_new(
            _: *mut CublasLtMatrixLayout,
            _: c_int,
            _: u64,
            _: u64,
            _: i64,
        ) -> CublasStatus {
            CUBLAS_STATUS_SUCCESS
        }
        unsafe extern "system" fn lt_pref_new(_: *mut CublasLtMatmulPreference) -> CublasStatus {
            CUBLAS_STATUS_SUCCESS
        }
        unsafe extern "system" fn lt_heur(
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

        let base = CublasSymbols {
            cublas_create: mock_cublas_create,
            cublas_destroy: mock_cublas_destroy,
            cublas_set_stream: Some(mock_cublas_set_stream),
            cublas_set_workspace: None,
            cublas_sgemm: mock_cublas_sgemm,
            cublas_sgemm_strided_batched: None,
            cublas_gemm_ex: None,
            cublas_gemm_strided_batched_ex: None,
        };
        let lt_syms = CublasLtSymbols {
            cublas_lt_create: lt_create,
            cublas_lt_destroy: lt_destroy,
            cublas_lt_matmul_desc_create: lt_desc_new,
            cublas_lt_matmul_desc_destroy: lt_destroy,
            cublas_lt_matmul_desc_set_attribute: lt_desc_attr,
            cublas_lt_matrix_layout_create: lt_layout_new,
            cublas_lt_matrix_layout_destroy: lt_destroy,
            cublas_lt_matmul_preference_create: lt_pref_new,
            cublas_lt_matmul_preference_destroy: lt_destroy,
            cublas_lt_matmul_preference_set_attribute: lt_desc_attr,
            cublas_lt_matmul_algo_get_heuristic: lt_heur,
            cublas_lt_matmul: lt_mm,
        };
        assert!(LoadedCublas::from_symbols(base).lt_symbols.is_none());
        let with_lt = LoadedCublas::from_symbols_with_lt(base, lt_syms);
        let lt = with_lt.lt_symbols.expect("lt_symbols");
        let mut h: CublasLtHandle = ptr::null_mut();
        // SAFETY: Valid local mock cuBLASLt function pointers.
        assert_eq!(
            unsafe { (lt.cublas_lt_create)(&mut h) },
            CUBLAS_STATUS_SUCCESS
        );
        assert!(!h.is_null());
        // SAFETY: Valid local mock handle created above.
        assert_eq!(unsafe { (lt.cublas_lt_destroy)(h) }, CUBLAS_STATUS_SUCCESS);
    }
}
