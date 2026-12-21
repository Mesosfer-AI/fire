//! Runtime-loaded cuBLAS and cuBLASLt types, constants, symbol tables, and dynamic loader.

use std::ffi::{c_int, c_void};
use std::fmt;

use fire_types::{FireError, FireResult};
use libloading::Library;

use super::cuda_driver_api::CuStream;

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

// Optional cuBLAS function pointer signatures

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
