//! Optional runtime-loaded NVIDIA cuSOLVER dense linear algebra (`cusolverDn`) loader via
//! `libloading` with zero compile-time CUDA SDK dependencies.
//!
//! Probes `cusolver64_12.dll` / `cusolver64_11.dll` / `libcusolver.so.11` / `libcusolver.so` at
//! runtime, caches the result in a process-wide [`OnceLock`], and falls back cleanly without
//! panicking when cuSOLVER is absent on the host.

use std::ffi::{c_int, c_schar, c_void};
use std::fmt;
use std::sync::OnceLock;

use fire_types::{FireError, FireResult};
use libloading::Library;

/// cuSOLVER status code (`cusolverStatus_t`); `0` (`CUSOLVER_STATUS_SUCCESS`) indicates success.
pub type CuSolverStatusCode = c_int;

/// Opaque cuSOLVER dense handle (`cusolverDnHandle_t`).
pub type CuSolverDnHandle = *mut c_void;

/// cuBLAS triangular fill mode enum (`cublasFillMode_t`).
pub type CuBlasFillMode = c_int;

/// cuSOLVER eigenvalue computation mode (`cusolverEigMode_t`).
pub type CuSolverEigMode = c_int;

/// cuSOLVER success status (`CUSOLVER_STATUS_SUCCESS`).
pub const CUSOLVER_STATUS_SUCCESS: CuSolverStatusCode = 0;

/// Lower triangular fill mode (`CUBLAS_FILL_MODE_LOWER`).
pub const CUBLAS_FILL_MODE_LOWER: CuBlasFillMode = 0;

/// Upper triangular fill mode (`CUBLAS_FILL_MODE_UPPER`).
pub const CUBLAS_FILL_MODE_UPPER: CuBlasFillMode = 1;

/// Compute eigenvalues only (`CUSOLVER_EIG_MODE_NOVECTOR`).
pub const CUSOLVER_EIG_MODE_NOVECTOR: CuSolverEigMode = 0;

/// Compute eigenvalues and eigenvectors (`CUSOLVER_EIG_MODE_VECTOR`).
pub const CUSOLVER_EIG_MODE_VECTOR: CuSolverEigMode = 1;

// --- cuSOLVER Dense (`cusolverDn`) C-ABI function pointer signatures ---

pub type FnCusolverDnCreate =
    unsafe extern "system" fn(handle: *mut CuSolverDnHandle) -> CuSolverStatusCode;
pub type FnCusolverDnDestroy =
    unsafe extern "system" fn(handle: CuSolverDnHandle) -> CuSolverStatusCode;

pub type FnCusolverDnSpotrf = unsafe extern "system" fn(
    handle: CuSolverDnHandle,
    uplo: CuBlasFillMode,
    n: c_int,
    a: *mut f32,
    lda: c_int,
    workspace: *mut f32,
    lwork: c_int,
    dev_info: *mut c_int,
) -> CuSolverStatusCode;

pub type FnCusolverDnDpotrf = unsafe extern "system" fn(
    handle: CuSolverDnHandle,
    uplo: CuBlasFillMode,
    n: c_int,
    a: *mut f64,
    lda: c_int,
    workspace: *mut f64,
    lwork: c_int,
    dev_info: *mut c_int,
) -> CuSolverStatusCode;

pub type FnCusolverDnSgeqrf = unsafe extern "system" fn(
    handle: CuSolverDnHandle,
    m: c_int,
    n: c_int,
    a: *mut f32,
    lda: c_int,
    tau: *mut f32,
    workspace: *mut f32,
    lwork: c_int,
    dev_info: *mut c_int,
) -> CuSolverStatusCode;

pub type FnCusolverDnDgeqrf = unsafe extern "system" fn(
    handle: CuSolverDnHandle,
    m: c_int,
    n: c_int,
    a: *mut f64,
    lda: c_int,
    tau: *mut f64,
    workspace: *mut f64,
    lwork: c_int,
    dev_info: *mut c_int,
) -> CuSolverStatusCode;

pub type FnCusolverDnSgesvd = unsafe extern "system" fn(
    handle: CuSolverDnHandle,
    jobu: c_schar,
    jobvt: c_schar,
    m: c_int,
    n: c_int,
    a: *mut f32,
    lda: c_int,
    s: *mut f32,
    u: *mut f32,
    ldu: c_int,
    vt: *mut f32,
    ldvt: c_int,
    work: *mut f32,
    lwork: c_int,
    rwork: *mut f32,
    info: *mut c_int,
) -> CuSolverStatusCode;

pub type FnCusolverDnDgesvd = unsafe extern "system" fn(
    handle: CuSolverDnHandle,
    jobu: c_schar,
    jobvt: c_schar,
    m: c_int,
    n: c_int,
    a: *mut f64,
    lda: c_int,
    s: *mut f64,
    u: *mut f64,
    ldu: c_int,
    vt: *mut f64,
    ldvt: c_int,
    work: *mut f64,
    lwork: c_int,
    rwork: *mut f64,
    info: *mut c_int,
) -> CuSolverStatusCode;

pub type FnCusolverDnSsyevd = unsafe extern "system" fn(
    handle: CuSolverDnHandle,
    jobz: CuSolverEigMode,
    uplo: CuBlasFillMode,
    n: c_int,
    a: *mut f32,
    lda: c_int,
    w: *mut f32,
    work: *mut f32,
    lwork: c_int,
    info: *mut c_int,
) -> CuSolverStatusCode;

pub type FnCusolverDnDsyevd = unsafe extern "system" fn(
    handle: CuSolverDnHandle,
    jobz: CuSolverEigMode,
    uplo: CuBlasFillMode,
    n: c_int,
    a: *mut f64,
    lda: c_int,
    w: *mut f64,
    work: *mut f64,
    lwork: c_int,
    info: *mut c_int,
) -> CuSolverStatusCode;

/// Runtime availability and dense solver capability summary for NVIDIA cuSOLVER (`cusolverDn`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CuSolverStatus {
    pub available: bool,
    pub has_potrf: bool,
    pub has_geqrf: bool,
    pub has_gesvd: bool,
    pub has_syevd: bool,
}

/// Resolved cuSOLVER Dense (`cusolverDn`) C-ABI function pointer table.
#[derive(Clone, Copy)]
pub struct CuSolverSymbols {
    pub cusolver_dn_create: FnCusolverDnCreate,
    pub cusolver_dn_destroy: FnCusolverDnDestroy,
    pub cusolver_dn_spotrf: Option<FnCusolverDnSpotrf>,
    pub cusolver_dn_dpotrf: Option<FnCusolverDnDpotrf>,
    pub cusolver_dn_sgeqrf: Option<FnCusolverDnSgeqrf>,
    pub cusolver_dn_dgeqrf: Option<FnCusolverDnDgeqrf>,
    pub cusolver_dn_sgesvd: Option<FnCusolverDnSgesvd>,
    pub cusolver_dn_dgesvd: Option<FnCusolverDnDgesvd>,
    pub cusolver_dn_ssyevd: Option<FnCusolverDnSsyevd>,
    pub cusolver_dn_dsyevd: Option<FnCusolverDnDsyevd>,
}

impl CuSolverSymbols {
    /// Summarizes which dense linear algebra decompositions are available in this symbol table.
    pub fn status(&self) -> CuSolverStatus {
        CuSolverStatus {
            available: true,
            has_potrf: self.cusolver_dn_spotrf.is_some() && self.cusolver_dn_dpotrf.is_some(),
            has_geqrf: self.cusolver_dn_sgeqrf.is_some() && self.cusolver_dn_dgeqrf.is_some(),
            has_gesvd: self.cusolver_dn_sgesvd.is_some() && self.cusolver_dn_dgesvd.is_some(),
            has_syevd: self.cusolver_dn_ssyevd.is_some() && self.cusolver_dn_dsyevd.is_some(),
        }
    }
}

impl fmt::Debug for CuSolverSymbols {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CuSolverSymbols")
            .field("status", &self.status())
            .finish()
    }
}

/// Owned cuSOLVER shared library handle paired with its resolved `cusolverDn` function table.
pub struct LoadedCuSolver {
    pub symbols: CuSolverSymbols,
    _lib: Option<Library>,
}

impl fmt::Debug for LoadedCuSolver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LoadedCuSolver")
            .field("dynamic_lib_loaded", &self._lib.is_some())
            .field("status", &self.status())
            .finish()
    }
}

/// Returns platform-standard NVIDIA cuSOLVER shared library filenames.
pub fn cusolver_library_candidates() -> &'static [&'static str] {
    #[cfg(target_os = "windows")]
    {
        &[
            "cusolver64_12.dll",
            "cusolver64_11.dll",
            "cusolver64_13.dll",
        ]
    }
    #[cfg(target_os = "linux")]
    {
        &[
            "libcusolver.so.11",
            "libcusolver.so.12",
            "libcusolver.so.13",
            "libcusolver.so",
        ]
    }
    #[cfg(target_os = "macos")]
    {
        &["libcusolver.dylib"]
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
    {
        &["libcusolver.so.11", "libcusolver.so"]
    }
}

macro_rules! load_cusolver_sym_opt {
    ($lib:expr, $name:literal, $ty:ty) => {{
        // SAFETY: `$name` is a NUL-terminated cuSOLVER symbol matching C-ABI signature `$ty`.
        // `Option<$ty>` + `lift_option` safely rejects null symbol addresses.
        unsafe { $lib.get::<Option<$ty>>($name) }
            .ok()
            .and_then(libloading::Symbol::lift_option)
            .map(|sym| *sym)
    }};
}

impl LoadedCuSolver {
    /// Attempts to dynamically load cuSOLVER using tiered CUDA library discovery.
    pub fn try_load() -> Option<Self> {
        let loaded = crate::cuda::lib_discovery::load_cuda_library_tiered(
            cusolver_library_candidates(),
            None,
            crate::cuda::lib_discovery::CudaCompanionKind::None,
        )?;
        Self::from_library(loaded.lib)
    }

    /// Attempts to dynamically load cuSOLVER from `candidates` and resolve `cusolverDn*` symbols.
    pub fn try_load_from_candidates(candidates: &[&str]) -> Option<Self> {
        let mut loaded = None;
        for name in candidates {
            // SAFETY: Loading optional NVIDIA cuSOLVER shared library by standard filename;
            // failure returns `None` cleanly.
            if let Ok(lib) = unsafe { Library::new(name) } {
                loaded = Some(lib);
                break;
            }
        }
        let lib = loaded?;
        Self::from_library(lib)
    }

    fn from_library(lib: Library) -> Option<Self> {
        let cusolver_dn_create =
            load_cusolver_sym_opt!(lib, b"cusolverDnCreate\0", FnCusolverDnCreate)?;
        let cusolver_dn_destroy =
            load_cusolver_sym_opt!(lib, b"cusolverDnDestroy\0", FnCusolverDnDestroy)?;

        let symbols = CuSolverSymbols {
            cusolver_dn_create,
            cusolver_dn_destroy,
            cusolver_dn_spotrf: load_cusolver_sym_opt!(
                lib,
                b"cusolverDnSpotrf\0",
                FnCusolverDnSpotrf
            ),
            cusolver_dn_dpotrf: load_cusolver_sym_opt!(
                lib,
                b"cusolverDnDpotrf\0",
                FnCusolverDnDpotrf
            ),
            cusolver_dn_sgeqrf: load_cusolver_sym_opt!(
                lib,
                b"cusolverDnSgeqrf\0",
                FnCusolverDnSgeqrf
            ),
            cusolver_dn_dgeqrf: load_cusolver_sym_opt!(
                lib,
                b"cusolverDnDgeqrf\0",
                FnCusolverDnDgeqrf
            ),
            cusolver_dn_sgesvd: load_cusolver_sym_opt!(
                lib,
                b"cusolverDnSgesvd\0",
                FnCusolverDnSgesvd
            ),
            cusolver_dn_dgesvd: load_cusolver_sym_opt!(
                lib,
                b"cusolverDnDgesvd\0",
                FnCusolverDnDgesvd
            ),
            cusolver_dn_ssyevd: load_cusolver_sym_opt!(
                lib,
                b"cusolverDnSsyevd\0",
                FnCusolverDnSsyevd
            ),
            cusolver_dn_dsyevd: load_cusolver_sym_opt!(
                lib,
                b"cusolverDnDsyevd\0",
                FnCusolverDnDsyevd
            ),
        };

        Some(Self {
            symbols,
            _lib: Some(lib),
        })
    }

    /// Constructs a [`LoadedCuSolver`] from an injected symbol table (for unit tests).
    pub fn from_symbols(symbols: CuSolverSymbols) -> Self {
        Self {
            symbols,
            _lib: None,
        }
    }

    /// Returns the capability summary for this loaded cuSOLVER instance.
    #[inline]
    pub fn status(&self) -> CuSolverStatus {
        self.symbols.status()
    }
}

/// Converts a cuSOLVER `cusolverStatus_t` code into `FireResult<()>`.
#[inline]
pub fn cusolver_check(status: CuSolverStatusCode, op: &str) -> FireResult<()> {
    if status == CUSOLVER_STATUS_SUCCESS {
        Ok(())
    } else {
        Err(FireError::BackendError(format!(
            "cuSOLVER '{op}' failed with cusolverStatus_t {status}"
        )))
    }
}

static CUSOLVER_CACHE: OnceLock<Option<LoadedCuSolver>> = OnceLock::new();

/// Returns the cached process-wide [`LoadedCuSolver`] handle, if cuSOLVER was dynamically loaded.
pub fn loaded_cusolver() -> Option<&'static LoadedCuSolver> {
    CUSOLVER_CACHE
        .get_or_init(LoadedCuSolver::try_load)
        .as_ref()
}

/// Probes and returns cached NVIDIA cuSOLVER (`cusolverDn`) availability and solver capabilities.
///
/// Never panics; returns an all-`false` [`CuSolverStatus`] when cuSOLVER is absent on the host.
pub fn cusolver_status() -> CuSolverStatus {
    loaded_cusolver()
        .map(LoadedCuSolver::status)
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static MOCK_CUSOLVER_CREATE_CALLS: AtomicUsize = AtomicUsize::new(0);
    static MOCK_CUSOLVER_DESTROY_CALLS: AtomicUsize = AtomicUsize::new(0);

    unsafe extern "system" fn mock_dn_create(handle: *mut CuSolverDnHandle) -> CuSolverStatusCode {
        if handle.is_null() {
            return 3;
        }
        MOCK_CUSOLVER_CREATE_CALLS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: Checked non-null output handle pointer.
        unsafe { *handle = 0x5017usize as CuSolverDnHandle };
        CUSOLVER_STATUS_SUCCESS
    }

    unsafe extern "system" fn mock_dn_destroy(handle: CuSolverDnHandle) -> CuSolverStatusCode {
        if handle.is_null() {
            return 3;
        }
        MOCK_CUSOLVER_DESTROY_CALLS.fetch_add(1, Ordering::Relaxed);
        CUSOLVER_STATUS_SUCCESS
    }

    unsafe extern "system" fn mock_dn_spotrf(
        _h: CuSolverDnHandle,
        _u: CuBlasFillMode,
        _n: c_int,
        _a: *mut f32,
        _lda: c_int,
        _w: *mut f32,
        _lw: c_int,
        _info: *mut c_int,
    ) -> CuSolverStatusCode {
        CUSOLVER_STATUS_SUCCESS
    }

    unsafe extern "system" fn mock_dn_dpotrf(
        _h: CuSolverDnHandle,
        _u: CuBlasFillMode,
        _n: c_int,
        _a: *mut f64,
        _lda: c_int,
        _w: *mut f64,
        _lw: c_int,
        _info: *mut c_int,
    ) -> CuSolverStatusCode {
        CUSOLVER_STATUS_SUCCESS
    }

    unsafe extern "system" fn mock_dn_sgeqrf(
        _h: CuSolverDnHandle,
        _m: c_int,
        _n: c_int,
        _a: *mut f32,
        _lda: c_int,
        _tau: *mut f32,
        _w: *mut f32,
        _lw: c_int,
        _info: *mut c_int,
    ) -> CuSolverStatusCode {
        CUSOLVER_STATUS_SUCCESS
    }

    unsafe extern "system" fn mock_dn_dgeqrf(
        _h: CuSolverDnHandle,
        _m: c_int,
        _n: c_int,
        _a: *mut f64,
        _lda: c_int,
        _tau: *mut f64,
        _w: *mut f64,
        _lw: c_int,
        _info: *mut c_int,
    ) -> CuSolverStatusCode {
        CUSOLVER_STATUS_SUCCESS
    }

    #[test]
    fn missing_cusolver_candidates_return_none_and_cached_probe_is_idempotent() {
        let missing = LoadedCuSolver::try_load_from_candidates(&[
            "__fire_missing_cusolver_0__.dll",
            "__fire_missing_libcusolver_1__.so.11",
        ]);
        assert!(missing.is_none());

        let st1 = cusolver_status();
        let st2 = cusolver_status();
        assert_eq!(st1, st2);
        if !st1.available {
            assert!(!st1.has_potrf);
            assert!(!st1.has_geqrf);
            assert!(!st1.has_gesvd);
            assert!(!st1.has_syevd);
        }
    }

    #[test]
    fn mock_cusolver_symbols_report_capabilities_and_roundtrip_handle() {
        let before_create = MOCK_CUSOLVER_CREATE_CALLS.load(Ordering::Relaxed);
        let before_destroy = MOCK_CUSOLVER_DESTROY_CALLS.load(Ordering::Relaxed);

        let solver = LoadedCuSolver::from_symbols(CuSolverSymbols {
            cusolver_dn_create: mock_dn_create,
            cusolver_dn_destroy: mock_dn_destroy,
            cusolver_dn_spotrf: Some(mock_dn_spotrf),
            cusolver_dn_dpotrf: Some(mock_dn_dpotrf),
            cusolver_dn_sgeqrf: Some(mock_dn_sgeqrf),
            cusolver_dn_dgeqrf: Some(mock_dn_dgeqrf),
            cusolver_dn_sgesvd: None,
            cusolver_dn_dgesvd: None,
            cusolver_dn_ssyevd: None,
            cusolver_dn_dsyevd: None,
        });

        let st = solver.status();
        assert!(st.available);
        assert!(st.has_potrf);
        assert!(st.has_geqrf);
        assert!(!st.has_gesvd);
        assert!(!st.has_syevd);

        let mut handle: CuSolverDnHandle = ptr::null_mut();
        // SAFETY: Valid local mock `cusolverDnCreate` symbol and output handle slot.
        let rc_create = unsafe { (solver.symbols.cusolver_dn_create)(&mut handle) };
        assert!(cusolver_check(rc_create, "cusolverDnCreate").is_ok());
        assert!(!handle.is_null());

        // SAFETY: Valid mock handle created above.
        let rc_destroy = unsafe { (solver.symbols.cusolver_dn_destroy)(handle) };
        assert!(cusolver_check(rc_destroy, "cusolverDnDestroy").is_ok());
        assert!(matches!(
            cusolver_check(3, "cusolverDnSpotrf"),
            Err(FireError::BackendError(_))
        ));

        assert_eq!(
            MOCK_CUSOLVER_CREATE_CALLS.load(Ordering::Relaxed),
            before_create + 1
        );
        assert_eq!(
            MOCK_CUSOLVER_DESTROY_CALLS.load(Ordering::Relaxed),
            before_destroy + 1
        );
    }
}
