//! Optional runtime-loaded AMD rocSOLVER (`rocsolver.dll` / `librocsolver.so.0` /
//! `librocsolver.so`) FFI loader via `libloading` with zero compile-time ROCm SDK dependencies.
//!
//! Probes Cholesky (`spotrf`/`dpotrf`), QR (`sgeqrf`/`dgeqrf`), SVD (`sgesvd`/`dgesvd`), and
//! symmetric eigendecomposition (`ssyevd`/`dsyevd`) entry points and caches probe status in a
//! process-wide `OnceLock`.

use std::ffi::{c_int, c_void};
use std::fmt;
use std::sync::OnceLock;

use libloading::Library;

/// rocBLAS / rocSOLVER status code (`rocblas_status`); `0` indicates success.
pub type RocblasStatus = c_int;

/// Opaque rocBLAS / rocSOLVER library handle (`rocblas_handle`).
pub type RocblasHandle = *mut c_void;

/// rocBLAS / rocSOLVER integer dimension type (`rocblas_int`).
pub type RocblasInt = c_int;

/// rocBLAS triangular matrix fill mode (`rocblas_fill`).
pub type RocblasFill = c_int;

/// rocBLAS singular-vector computation mode (`rocblas_svect`).
pub type RocblasSvect = c_int;

/// rocBLAS eigenvector computation mode (`rocblas_evect`).
pub type RocblasEvect = c_int;

/// rocBLAS workspace computation mode (`rocblas_workmode`).
pub type RocblasWorkmode = c_int;

/// rocBLAS / rocSOLVER success status (`rocblas_status_success`).
pub const ROCBLAS_STATUS_SUCCESS: RocblasStatus = 0;

// --- AMD rocSOLVER C-ABI function pointer signatures ---

pub type FnRocsolverSpotrf = unsafe extern "C" fn(
    handle: RocblasHandle,
    uplo: RocblasFill,
    n: RocblasInt,
    a: *mut f32,
    lda: RocblasInt,
    info: *mut RocblasInt,
) -> RocblasStatus;

pub type FnRocsolverDpotrf = unsafe extern "C" fn(
    handle: RocblasHandle,
    uplo: RocblasFill,
    n: RocblasInt,
    a: *mut f64,
    lda: RocblasInt,
    info: *mut RocblasInt,
) -> RocblasStatus;

pub type FnRocsolverSgeqrf = unsafe extern "C" fn(
    handle: RocblasHandle,
    m: RocblasInt,
    n: RocblasInt,
    a: *mut f32,
    lda: RocblasInt,
    ipiv: *mut f32,
) -> RocblasStatus;

pub type FnRocsolverDgeqrf = unsafe extern "C" fn(
    handle: RocblasHandle,
    m: RocblasInt,
    n: RocblasInt,
    a: *mut f64,
    lda: RocblasInt,
    ipiv: *mut f64,
) -> RocblasStatus;

pub type FnRocsolverSgesvd = unsafe extern "C" fn(
    handle: RocblasHandle,
    left_svect: RocblasSvect,
    right_svect: RocblasSvect,
    m: RocblasInt,
    n: RocblasInt,
    a: *mut f32,
    lda: RocblasInt,
    s: *mut f32,
    u: *mut f32,
    ldu: RocblasInt,
    v: *mut f32,
    ldv: RocblasInt,
    e: *mut f32,
    fast_alg: RocblasWorkmode,
    info: *mut RocblasInt,
) -> RocblasStatus;

pub type FnRocsolverDgesvd = unsafe extern "C" fn(
    handle: RocblasHandle,
    left_svect: RocblasSvect,
    right_svect: RocblasSvect,
    m: RocblasInt,
    n: RocblasInt,
    a: *mut f64,
    lda: RocblasInt,
    s: *mut f64,
    u: *mut f64,
    ldu: RocblasInt,
    v: *mut f64,
    ldv: RocblasInt,
    e: *mut f64,
    fast_alg: RocblasWorkmode,
    info: *mut RocblasInt,
) -> RocblasStatus;

pub type FnRocsolverSsyevd = unsafe extern "C" fn(
    handle: RocblasHandle,
    evect: RocblasEvect,
    uplo: RocblasFill,
    n: RocblasInt,
    a: *mut f32,
    lda: RocblasInt,
    d: *mut f32,
    e: *mut f32,
    info: *mut RocblasInt,
) -> RocblasStatus;

pub type FnRocsolverDsyevd = unsafe extern "C" fn(
    handle: RocblasHandle,
    evect: RocblasEvect,
    uplo: RocblasFill,
    n: RocblasInt,
    a: *mut f64,
    lda: RocblasInt,
    d: *mut f64,
    e: *mut f64,
    info: *mut RocblasInt,
) -> RocblasStatus;

/// Optional resolved AMD rocSOLVER dense linear-algebra entry points.
#[derive(Clone, Copy, Default)]
pub struct RocSolverSymbols {
    pub rocsolver_spotrf: Option<FnRocsolverSpotrf>,
    pub rocsolver_dpotrf: Option<FnRocsolverDpotrf>,
    pub rocsolver_sgeqrf: Option<FnRocsolverSgeqrf>,
    pub rocsolver_dgeqrf: Option<FnRocsolverDgeqrf>,
    pub rocsolver_sgesvd: Option<FnRocsolverSgesvd>,
    pub rocsolver_dgesvd: Option<FnRocsolverDgesvd>,
    pub rocsolver_ssyevd: Option<FnRocsolverSsyevd>,
    pub rocsolver_dsyevd: Option<FnRocsolverDsyevd>,
}

impl RocSolverSymbols {
    /// Summarizes which rocSOLVER decomposition families were resolved (requiring both single- and
    /// double-precision entry points per decomposition family).
    #[inline]
    pub fn status(&self) -> RocSolverStatus {
        let has_potrf = self.rocsolver_spotrf.is_some() && self.rocsolver_dpotrf.is_some();
        let has_geqrf = self.rocsolver_sgeqrf.is_some() && self.rocsolver_dgeqrf.is_some();
        let has_gesvd = self.rocsolver_sgesvd.is_some() && self.rocsolver_dgesvd.is_some();
        let has_syevd = self.rocsolver_ssyevd.is_some() && self.rocsolver_dsyevd.is_some();
        RocSolverStatus {
            available: has_potrf || has_geqrf || has_gesvd || has_syevd,
            has_potrf,
            has_geqrf,
            has_gesvd,
            has_syevd,
        }
    }
}

impl fmt::Debug for RocSolverSymbols {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RocSolverSymbols")
            .field("spotrf", &self.rocsolver_spotrf.is_some())
            .field("dpotrf", &self.rocsolver_dpotrf.is_some())
            .field("sgeqrf", &self.rocsolver_sgeqrf.is_some())
            .field("dgeqrf", &self.rocsolver_dgeqrf.is_some())
            .field("sgesvd", &self.rocsolver_sgesvd.is_some())
            .field("dgesvd", &self.rocsolver_dgesvd.is_some())
            .field("ssyevd", &self.rocsolver_ssyevd.is_some())
            .field("dsyevd", &self.rocsolver_dsyevd.is_some())
            .finish()
    }
}

/// Availability summary of dynamically probed AMD rocSOLVER linear-algebra kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RocSolverStatus {
    pub available: bool,
    pub has_potrf: bool,
    pub has_geqrf: bool,
    pub has_gesvd: bool,
    pub has_syevd: bool,
}

/// Owned dynamically-loaded AMD rocSOLVER library handle paired with resolved symbols.
pub struct LoadedRocSolver {
    pub symbols: RocSolverSymbols,
    _lib: Option<Library>,
}

impl fmt::Debug for LoadedRocSolver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LoadedRocSolver")
            .field("dynamic_lib_loaded", &self._lib.is_some())
            .field("status", &self.status())
            .finish()
    }
}

/// Returns platform-standard AMD rocSOLVER shared library filenames.
pub fn rocsolver_library_candidates() -> &'static [&'static str] {
    #[cfg(target_os = "windows")]
    {
        &["rocsolver.dll", "librocsolver.dll"]
    }
    #[cfg(target_os = "linux")]
    {
        &["librocsolver.so.0", "librocsolver.so"]
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    {
        &["librocsolver.so.0", "librocsolver.so"]
    }
}

macro_rules! load_rocsolver_sym_opt {
    ($lib:expr, $name:literal, $ty:ty) => {{
        // SAFETY: `$name` is a NUL-terminated rocSOLVER C symbol matching ABI `$ty`.
        // `Option<$ty>` + `lift_option` safely rejects null addresses.
        unsafe { $lib.get::<Option<$ty>>($name) }
            .ok()
            .and_then(libloading::Symbol::lift_option)
            .map(|sym| *sym)
    }};
}

impl LoadedRocSolver {
    /// Attempts to dynamically load AMD rocSOLVER from platform-standard library filenames.
    pub fn try_load() -> Option<Self> {
        Self::try_load_from_candidates(rocsolver_library_candidates())
    }

    /// Attempts to dynamically load AMD rocSOLVER from `candidates` and resolve optional symbols.
    pub fn try_load_from_candidates(candidates: &[&str]) -> Option<Self> {
        for name in candidates {
            // SAFETY: Loading optional AMD rocSOLVER shared library by standard filename.
            let Ok(lib) = (unsafe { Library::new(name) }) else {
                continue;
            };
            let symbols = RocSolverSymbols {
                rocsolver_spotrf: load_rocsolver_sym_opt!(
                    lib,
                    b"rocsolver_spotrf\0",
                    FnRocsolverSpotrf
                ),
                rocsolver_dpotrf: load_rocsolver_sym_opt!(
                    lib,
                    b"rocsolver_dpotrf\0",
                    FnRocsolverDpotrf
                ),
                rocsolver_sgeqrf: load_rocsolver_sym_opt!(
                    lib,
                    b"rocsolver_sgeqrf\0",
                    FnRocsolverSgeqrf
                ),
                rocsolver_dgeqrf: load_rocsolver_sym_opt!(
                    lib,
                    b"rocsolver_dgeqrf\0",
                    FnRocsolverDgeqrf
                ),
                rocsolver_sgesvd: load_rocsolver_sym_opt!(
                    lib,
                    b"rocsolver_sgesvd\0",
                    FnRocsolverSgesvd
                ),
                rocsolver_dgesvd: load_rocsolver_sym_opt!(
                    lib,
                    b"rocsolver_dgesvd\0",
                    FnRocsolverDgesvd
                ),
                rocsolver_ssyevd: load_rocsolver_sym_opt!(
                    lib,
                    b"rocsolver_ssyevd\0",
                    FnRocsolverSsyevd
                ),
                rocsolver_dsyevd: load_rocsolver_sym_opt!(
                    lib,
                    b"rocsolver_dsyevd\0",
                    FnRocsolverDsyevd
                ),
            };
            if symbols.status().available {
                return Some(Self {
                    symbols,
                    _lib: Some(lib),
                });
            }
        }
        None
    }

    /// Constructs a [`LoadedRocSolver`] from an injected [`RocSolverSymbols`] table (for unit tests).
    pub fn from_symbols(symbols: RocSolverSymbols) -> Self {
        Self {
            symbols,
            _lib: None,
        }
    }

    /// Returns the availability summary for all resolved rocSOLVER decomposition families.
    #[inline]
    pub fn status(&self) -> RocSolverStatus {
        self.symbols.status()
    }
}

static ROCSOLVER_LOADED: OnceLock<Option<LoadedRocSolver>> = OnceLock::new();

/// Returns a reference to the process-wide cached [`LoadedRocSolver`] instance, if loaded.
pub fn loaded_rocsolver() -> Option<&'static LoadedRocSolver> {
    ROCSOLVER_LOADED
        .get_or_init(LoadedRocSolver::try_load)
        .as_ref()
}

/// Returns the process-wide cached [`RocSolverStatus`] probe result (never panics).
pub fn rocsolver_status() -> RocSolverStatus {
    loaded_rocsolver().map_or_else(RocSolverStatus::default, LoadedRocSolver::status)
}

#[cfg(test)]
mod tests {
    use super::*;

    unsafe extern "C" fn mock_spotrf(
        _handle: RocblasHandle,
        _uplo: RocblasFill,
        _n: RocblasInt,
        _a: *mut f32,
        _lda: RocblasInt,
        _info: *mut RocblasInt,
    ) -> RocblasStatus {
        ROCBLAS_STATUS_SUCCESS
    }

    unsafe extern "C" fn mock_dpotrf(
        _handle: RocblasHandle,
        _uplo: RocblasFill,
        _n: RocblasInt,
        _a: *mut f64,
        _lda: RocblasInt,
        _info: *mut RocblasInt,
    ) -> RocblasStatus {
        ROCBLAS_STATUS_SUCCESS
    }

    unsafe extern "C" fn mock_sgeqrf(
        _handle: RocblasHandle,
        _m: RocblasInt,
        _n: RocblasInt,
        _a: *mut f32,
        _lda: RocblasInt,
        _ipiv: *mut f32,
    ) -> RocblasStatus {
        ROCBLAS_STATUS_SUCCESS
    }

    unsafe extern "C" fn mock_dgeqrf(
        _handle: RocblasHandle,
        _m: RocblasInt,
        _n: RocblasInt,
        _a: *mut f64,
        _lda: RocblasInt,
        _ipiv: *mut f64,
    ) -> RocblasStatus {
        ROCBLAS_STATUS_SUCCESS
    }

    #[allow(clippy::too_many_arguments)]
    unsafe extern "C" fn mock_sgesvd(
        _handle: RocblasHandle,
        _left_svect: RocblasSvect,
        _right_svect: RocblasSvect,
        _m: RocblasInt,
        _n: RocblasInt,
        _a: *mut f32,
        _lda: RocblasInt,
        _s: *mut f32,
        _u: *mut f32,
        _ldu: RocblasInt,
        _v: *mut f32,
        _ldv: RocblasInt,
        _e: *mut f32,
        _fast_alg: RocblasWorkmode,
        _info: *mut RocblasInt,
    ) -> RocblasStatus {
        ROCBLAS_STATUS_SUCCESS
    }

    #[allow(clippy::too_many_arguments)]
    unsafe extern "C" fn mock_dgesvd(
        _handle: RocblasHandle,
        _left_svect: RocblasSvect,
        _right_svect: RocblasSvect,
        _m: RocblasInt,
        _n: RocblasInt,
        _a: *mut f64,
        _lda: RocblasInt,
        _s: *mut f64,
        _u: *mut f64,
        _ldu: RocblasInt,
        _v: *mut f64,
        _ldv: RocblasInt,
        _e: *mut f64,
        _fast_alg: RocblasWorkmode,
        _info: *mut RocblasInt,
    ) -> RocblasStatus {
        ROCBLAS_STATUS_SUCCESS
    }

    #[allow(clippy::too_many_arguments)]
    unsafe extern "C" fn mock_ssyevd(
        _handle: RocblasHandle,
        _evect: RocblasEvect,
        _uplo: RocblasFill,
        _n: RocblasInt,
        _a: *mut f32,
        _lda: RocblasInt,
        _d: *mut f32,
        _e: *mut f32,
        _info: *mut RocblasInt,
    ) -> RocblasStatus {
        ROCBLAS_STATUS_SUCCESS
    }

    #[allow(clippy::too_many_arguments)]
    unsafe extern "C" fn mock_dsyevd(
        _handle: RocblasHandle,
        _evect: RocblasEvect,
        _uplo: RocblasFill,
        _n: RocblasInt,
        _a: *mut f64,
        _lda: RocblasInt,
        _d: *mut f64,
        _e: *mut f64,
        _info: *mut RocblasInt,
    ) -> RocblasStatus {
        ROCBLAS_STATUS_SUCCESS
    }

    #[test]
    fn missing_rocsolver_candidates_return_none() {
        let missing = LoadedRocSolver::try_load_from_candidates(&[
            "__fire_missing_rocsolver_0__.dll",
            "__fire_missing_librocsolver_1__.so.0",
        ]);
        assert!(missing.is_none());
    }

    #[test]
    fn live_rocsolver_status_is_cached_and_consistent() {
        let st1 = rocsolver_status();
        let st2 = rocsolver_status();
        assert_eq!(st1, st2);
        assert_eq!(
            st1.available,
            st1.has_potrf || st1.has_geqrf || st1.has_gesvd || st1.has_syevd
        );
    }

    #[test]
    fn injected_rocsolver_symbols_report_exact_status() {
        let empty = LoadedRocSolver::from_symbols(RocSolverSymbols::default());
        assert_eq!(empty.status(), RocSolverStatus::default());

        let partial = LoadedRocSolver::from_symbols(RocSolverSymbols {
            rocsolver_spotrf: Some(mock_spotrf),
            rocsolver_dpotrf: Some(mock_dpotrf),
            rocsolver_ssyevd: Some(mock_ssyevd),
            rocsolver_dsyevd: Some(mock_dsyevd),
            ..RocSolverSymbols::default()
        });
        assert_eq!(
            partial.status(),
            RocSolverStatus {
                available: true,
                has_potrf: true,
                has_geqrf: false,
                has_gesvd: false,
                has_syevd: true,
            }
        );

        let single_only = LoadedRocSolver::from_symbols(RocSolverSymbols {
            rocsolver_spotrf: Some(mock_spotrf),
            ..RocSolverSymbols::default()
        });
        assert!(!single_only.status().has_potrf);

        let full = LoadedRocSolver::from_symbols(RocSolverSymbols {
            rocsolver_spotrf: Some(mock_spotrf),
            rocsolver_dpotrf: Some(mock_dpotrf),
            rocsolver_sgeqrf: Some(mock_sgeqrf),
            rocsolver_dgeqrf: Some(mock_dgeqrf),
            rocsolver_sgesvd: Some(mock_sgesvd),
            rocsolver_dgesvd: Some(mock_dgesvd),
            rocsolver_ssyevd: Some(mock_ssyevd),
            rocsolver_dsyevd: Some(mock_dsyevd),
        });
        assert_eq!(
            full.status(),
            RocSolverStatus {
                available: true,
                has_potrf: true,
                has_geqrf: true,
                has_gesvd: true,
                has_syevd: true,
            }
        );
    }
}
