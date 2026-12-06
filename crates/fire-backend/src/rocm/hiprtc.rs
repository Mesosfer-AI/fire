//! Runtime-loaded AMD HIPRTC (`hiprtc64*.dll` / `libhiprtc.so.6` / `libhiprtc.so`) HSACO
//! compiler and two-tier HSACO cache (in-memory `HashMap` + `.fire_cache/rocm/<hash>.hsaco`
//! atomic disk cache).

use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_void, CString};
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::time::Instant;

use fire_types::{FireError, FireResult};
use libloading::Library;

/// HIPRTC status code (`hiprtcResult`); `0` (`HIPRTC_SUCCESS`) indicates success.
pub type HiprtcResult = c_int;

/// Opaque HIPRTC program handle (`hiprtcProgram`).
pub type HiprtcProgram = *mut c_void;

/// HIPRTC success status (`HIPRTC_SUCCESS`).
pub const HIPRTC_SUCCESS: HiprtcResult = 0;

/// Default relative directory for persisted HIPRTC HSACO binary code objects.
pub const ROCM_DISK_CACHE_REL_DIR: &str = ".fire_cache/rocm";

// --- HIPRTC C-ABI function pointer signatures ---

pub type FnHiprtcCreateProgram = unsafe extern "C" fn(
    prog: *mut HiprtcProgram,
    src: *const c_char,
    name: *const c_char,
    num_headers: c_int,
    headers: *const *const c_char,
    include_names: *const *const c_char,
) -> HiprtcResult;

pub type FnHiprtcCompileProgram = unsafe extern "C" fn(
    prog: HiprtcProgram,
    num_options: c_int,
    options: *const *const c_char,
) -> HiprtcResult;

pub type FnHiprtcGetCodeSize =
    unsafe extern "C" fn(prog: HiprtcProgram, code_size_ret: *mut usize) -> HiprtcResult;

pub type FnHiprtcGetCode =
    unsafe extern "C" fn(prog: HiprtcProgram, code: *mut c_char) -> HiprtcResult;

pub type FnHiprtcGetProgramLogSize =
    unsafe extern "C" fn(prog: HiprtcProgram, log_size_ret: *mut usize) -> HiprtcResult;

pub type FnHiprtcGetProgramLog =
    unsafe extern "C" fn(prog: HiprtcProgram, log: *mut c_char) -> HiprtcResult;

pub type FnHiprtcDestroyProgram = unsafe extern "C" fn(prog: *mut HiprtcProgram) -> HiprtcResult;

/// Injectable HIPRTC C-ABI symbol table so compilation and caching can be tested without AMD hardware.
#[derive(Clone, Copy)]
pub struct HiprtcSymbols {
    pub hiprtc_create_program: FnHiprtcCreateProgram,
    pub hiprtc_compile_program: FnHiprtcCompileProgram,
    pub hiprtc_get_code_size: FnHiprtcGetCodeSize,
    pub hiprtc_get_code: FnHiprtcGetCode,
    pub hiprtc_get_program_log_size: FnHiprtcGetProgramLogSize,
    pub hiprtc_get_program_log: FnHiprtcGetProgramLog,
    pub hiprtc_destroy_program: FnHiprtcDestroyProgram,
}

impl fmt::Debug for HiprtcSymbols {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HiprtcSymbols").finish()
    }
}

/// Returns platform-standard AMD HIPRTC shared library filenames.
pub fn hiprtc_library_candidates() -> &'static [&'static str] {
    #[cfg(target_os = "windows")]
    {
        &[
            "hiprtc64.dll",
            "hiprtc64_0602.dll",
            "hiprtc64_0601.dll",
            "hiprtc64_0600.dll",
            "hiprtc.dll",
            "amdhip64.dll",
            "amdhip64_6.dll",
        ]
    }
    #[cfg(target_os = "linux")]
    {
        &[
            "libhiprtc.so.6",
            "libhiprtc.so",
            "libamdhip64.so.6",
            "libamdhip64.so",
        ]
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    {
        &["libhiprtc.so.6", "libhiprtc.so"]
    }
}

macro_rules! load_hiprtc_sym_opt {
    ($lib:expr, $name:literal, $ty:ty) => {{
        // SAFETY: `$name` is a NUL-terminated HIPRTC C symbol matching signature `$ty`.
        // `Option<$ty>` + `lift_option` safely rejects null symbol addresses.
        unsafe { $lib.get::<Option<$ty>>($name) }
            .ok()
            .and_then(libloading::Symbol::lift_option)
            .map(|sym| *sym)
    }};
}

/// Dynamically loaded AMD HIPRTC runtime compiler keeping its shared library alive.
pub struct HiprtcCompiler {
    symbols: HiprtcSymbols,
    _lib: Option<Library>,
}

impl fmt::Debug for HiprtcCompiler {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HiprtcCompiler")
            .field("dynamic_lib_loaded", &self._lib.is_some())
            .finish()
    }
}

/// RAII guard ensuring `hiprtcDestroyProgram` runs on every exit path.
struct HiprtcProgramGuard {
    prog: HiprtcProgram,
    destroy: FnHiprtcDestroyProgram,
}

impl Drop for HiprtcProgramGuard {
    fn drop(&mut self) {
        if !self.prog.is_null() {
            // SAFETY: `self.prog` was created by `hiprtcCreateProgram` and is destroyed once here.
            unsafe {
                let _ = (self.destroy)(&mut self.prog);
            }
        }
    }
}

impl HiprtcCompiler {
    /// Dynamically loads HIPRTC from standard platform shared library filenames.
    pub fn try_load() -> FireResult<Self> {
        Self::try_load_from_candidates(hiprtc_library_candidates())
    }

    /// Dynamically loads HIPRTC from `candidates` and resolves all 7 required C symbols.
    pub fn try_load_from_candidates(candidates: &[&str]) -> FireResult<Self> {
        for name in candidates {
            // SAFETY: Attempting to load AMD HIPRTC shared library by filename; failure falls
            // through to the next candidate and ultimately returns `BackendUnavailable`.
            let Ok(lib) = (unsafe { Library::new(name) }) else {
                continue;
            };
            let Some(hiprtc_create_program) =
                load_hiprtc_sym_opt!(lib, b"hiprtcCreateProgram\0", FnHiprtcCreateProgram)
            else {
                continue;
            };
            let Some(hiprtc_compile_program) =
                load_hiprtc_sym_opt!(lib, b"hiprtcCompileProgram\0", FnHiprtcCompileProgram)
            else {
                continue;
            };
            let Some(hiprtc_get_code_size) =
                load_hiprtc_sym_opt!(lib, b"hiprtcGetCodeSize\0", FnHiprtcGetCodeSize)
            else {
                continue;
            };
            let Some(hiprtc_get_code) =
                load_hiprtc_sym_opt!(lib, b"hiprtcGetCode\0", FnHiprtcGetCode)
            else {
                continue;
            };
            let Some(hiprtc_get_program_log_size) =
                load_hiprtc_sym_opt!(lib, b"hiprtcGetProgramLogSize\0", FnHiprtcGetProgramLogSize)
            else {
                continue;
            };
            let Some(hiprtc_get_program_log) =
                load_hiprtc_sym_opt!(lib, b"hiprtcGetProgramLog\0", FnHiprtcGetProgramLog)
            else {
                continue;
            };
            let Some(hiprtc_destroy_program) =
                load_hiprtc_sym_opt!(lib, b"hiprtcDestroyProgram\0", FnHiprtcDestroyProgram)
            else {
                continue;
            };

            return Ok(Self {
                symbols: HiprtcSymbols {
                    hiprtc_create_program,
                    hiprtc_compile_program,
                    hiprtc_get_code_size,
                    hiprtc_get_code,
                    hiprtc_get_program_log_size,
                    hiprtc_get_program_log,
                    hiprtc_destroy_program,
                },
                _lib: Some(lib),
            });
        }

        Err(FireError::BackendUnavailable(
            "AMD HIPRTC library (hiprtc64*.dll / libhiprtc.so.6 / libhiprtc.so) is not available"
                .into(),
        ))
    }

    /// Constructs a [`HiprtcCompiler`] from an injected [`HiprtcSymbols`] table (for unit tests).
    pub fn from_symbols(symbols: HiprtcSymbols) -> Self {
        Self {
            symbols,
            _lib: None,
        }
    }

    /// Compiles HIP C++ `source` into an HSACO ELF code object byte buffer.
    pub fn compile_to_hsaco(
        &self,
        name: &str,
        source: &str,
        options: &[&str],
    ) -> FireResult<Vec<u8>> {
        let c_name = CString::new(name).map_err(|e| {
            FireError::InvalidArgument(format!("Invalid HIPRTC program name '{name}': {e}"))
        })?;
        let c_src = CString::new(source).map_err(|e| {
            FireError::InvalidArgument(format!("HIPRTC source contains interior NUL byte: {e}"))
        })?;

        let mut c_opts = Vec::with_capacity(options.len());
        for &opt in options {
            c_opts.push(CString::new(opt).map_err(|e| {
                FireError::InvalidArgument(format!("Invalid HIPRTC option '{opt}': {e}"))
            })?);
        }
        let opt_ptrs: Vec<*const c_char> = c_opts.iter().map(|s| s.as_ptr()).collect();
        let num_opts = c_int::try_from(opt_ptrs.len())
            .map_err(|_| FireError::InvalidArgument("Too many HIPRTC compiler options".into()))?;

        let mut prog: HiprtcProgram = ptr::null_mut();
        // SAFETY: `c_src` and `c_name` are valid NUL-terminated C strings alive across the call;
        // `num_headers == 0` with null header/include arrays adheres to the HIPRTC API contract.
        let create_st = unsafe {
            (self.symbols.hiprtc_create_program)(
                &mut prog,
                c_src.as_ptr(),
                c_name.as_ptr(),
                0,
                ptr::null(),
                ptr::null(),
            )
        };
        if create_st != HIPRTC_SUCCESS || prog.is_null() {
            return Err(FireError::BackendError(format!(
                "hiprtcCreateProgram('{name}') failed with hiprtcResult {create_st}"
            )));
        }

        let guard = HiprtcProgramGuard {
            prog,
            destroy: self.symbols.hiprtc_destroy_program,
        };

        let opts_ptr = if opt_ptrs.is_empty() {
            ptr::null()
        } else {
            opt_ptrs.as_ptr()
        };
        // SAFETY: `guard.prog` is a valid HIPRTC program handle and `opts_ptr` points to
        // `num_opts` valid NUL-terminated option strings (or is null when `num_opts == 0`).
        let compile_st =
            unsafe { (self.symbols.hiprtc_compile_program)(guard.prog, num_opts, opts_ptr) };
        if compile_st != HIPRTC_SUCCESS {
            let log = self.fetch_program_log(guard.prog);
            return Err(FireError::BackendError(format!(
                "HIPRTC compilation failed for '{name}' (code {compile_st}): {log}"
            )));
        }

        let mut code_size: usize = 0;
        // SAFETY: `guard.prog` compiled successfully and `&mut code_size` is a valid output slot.
        let size_st = unsafe { (self.symbols.hiprtc_get_code_size)(guard.prog, &mut code_size) };
        if size_st != HIPRTC_SUCCESS || code_size == 0 {
            return Err(FireError::BackendError(format!(
                "hiprtcGetCodeSize('{name}') failed with hiprtcResult {size_st} (size={code_size})"
            )));
        }

        let mut hsaco = vec![0u8; code_size];
        // SAFETY: `hsaco` has exact writable capacity `code_size` reported by `hiprtcGetCodeSize`.
        let get_st = unsafe {
            (self.symbols.hiprtc_get_code)(guard.prog, hsaco.as_mut_ptr().cast::<c_char>())
        };
        if get_st != HIPRTC_SUCCESS {
            return Err(FireError::BackendError(format!(
                "hiprtcGetCode('{name}') failed with hiprtcResult {get_st}"
            )));
        }

        Ok(hsaco)
    }

    fn fetch_program_log(&self, prog: HiprtcProgram) -> String {
        let mut log_size: usize = 0;
        // SAFETY: `prog` is a valid HIPRTC program handle and `&mut log_size` is valid.
        let sz_st = unsafe { (self.symbols.hiprtc_get_program_log_size)(prog, &mut log_size) };
        if sz_st != HIPRTC_SUCCESS || log_size == 0 {
            return String::from("<no HIPRTC compile log>");
        }
        let mut buf = vec![0u8; log_size];
        // SAFETY: `buf` has exact writable size `log_size` returned by `hiprtcGetProgramLogSize`.
        let st = unsafe {
            (self.symbols.hiprtc_get_program_log)(prog, buf.as_mut_ptr().cast::<c_char>())
        };
        if st != HIPRTC_SUCCESS {
            return String::from("<failed to read HIPRTC compile log>");
        }
        String::from_utf8_lossy(&buf)
            .trim_end_matches('\0')
            .trim()
            .to_string()
    }
}

/// Which cache tier satisfied an [`HsacoCache::get_or_compile`] request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HsacoCacheHit {
    /// Served directly from the in-memory `HashMap`.
    Memory,
    /// Loaded from `.fire_cache/rocm/<hash>.hsaco` on disk without invoking HIPRTC.
    Disk,
    /// Cold-compiled via HIPRTC and persisted to both memory and disk caches.
    Compiled,
}

impl HsacoCacheHit {
    /// Returns `true` for either a Tier-1 memory hit or a Tier-2 disk hit.
    #[inline]
    pub const fn is_hit(self) -> bool {
        matches!(self, Self::Memory | Self::Disk)
    }
}

/// Deterministic 64-bit FNV-1a hash stable across process restarts for disk HSACO caching.
pub fn fnv1a_64_parts(parts: &[&str]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for part in parts {
        for &byte in part.as_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        hash ^= 0xff;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// Monotonic counter ensuring unique temporary filenames for atomic `.hsaco` cache writes.
static ATOMIC_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Atomically writes `bytes` to `target` via a unique sibling `.tmp` file and `fs::rename`.
fn write_file_atomic(target: &Path, bytes: &[u8]) {
    if let Some(parent) = target.parent() {
        if fs::create_dir_all(parent).is_err() {
            return;
        }
    }
    let seq = ATOMIC_TMP_SEQ.fetch_add(1, AtomicOrdering::Relaxed);
    let base_name = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("cache.hsaco");
    let tmp_path = target.with_file_name(format!("{base_name}.{}.{seq}.tmp", std::process::id()));
    if fs::write(&tmp_path, bytes).is_err() {
        let _ = fs::remove_file(&tmp_path);
        return;
    }
    if fs::rename(&tmp_path, target).is_err() {
        // On Windows, `fs::rename` fails when `target` already exists from a concurrent writer.
        let _ = fs::remove_file(target);
        if fs::rename(&tmp_path, target).is_err() {
            let _ = fs::remove_file(&tmp_path);
        }
    }
}

/// Removes persisted ROCm HSACO files under `.fire_cache/rocm/` (best-effort).
pub fn clear_disk_cache_dir() {
    let dir = PathBuf::from(ROCM_DISK_CACHE_REL_DIR);
    if dir.exists() {
        let _ = fs::remove_dir_all(&dir);
    }
}

/// Two-tier compiled ROCm HSACO cache (in-memory `HashMap` + `.fire_cache/rocm/<hash>.hsaco` disk cache).
#[derive(Debug)]
pub struct HsacoCache {
    entries: HashMap<u64, Vec<u8>>,
    cache_dir: PathBuf,
    fingerprint: String,
}

impl HsacoCache {
    /// Creates a new two-tier HSACO cache persisting `.hsaco` binaries under `.fire_cache/rocm/`.
    pub fn new(fingerprint: impl Into<String>) -> Self {
        Self::with_dir(PathBuf::from(ROCM_DISK_CACHE_REL_DIR), fingerprint)
    }

    /// Creates a two-tier HSACO cache backed by a custom disk directory `cache_dir`.
    pub fn with_dir(cache_dir: PathBuf, fingerprint: impl Into<String>) -> Self {
        Self {
            entries: HashMap::new(),
            cache_dir,
            fingerprint: fingerprint.into(),
        }
    }

    /// Returns the disk directory used for `.hsaco` cache files.
    pub fn cache_dir(&self) -> &Path {
        &self.cache_dir
    }

    /// Computes the deterministic 64-bit cache key for `(kernel_name, source, options)`.
    pub fn cache_key(&self, kernel_name: &str, source: &str, options: &[&str]) -> u64 {
        let mut parts: Vec<&str> = Vec::with_capacity(3 + options.len());
        parts.push(&self.fingerprint);
        parts.push(kernel_name);
        parts.push(source);
        parts.extend_from_slice(options);
        fnv1a_64_parts(&parts)
    }

    /// Returns the on-disk `.hsaco` path for `key`.
    pub fn disk_path_for_key(&self, key: u64) -> PathBuf {
        self.cache_dir.join(format!("{key:016x}.hsaco"))
    }

    /// Returns `(hsaco_bytes, elapsed_us, tier)` from memory cache, disk `.hsaco` cache, or HIPRTC cold compile.
    pub fn get_or_compile(
        &mut self,
        compiler: &HiprtcCompiler,
        kernel_name: &str,
        source: &str,
        options: &[&str],
    ) -> FireResult<(Vec<u8>, u64, HsacoCacheHit)> {
        let key = self.cache_key(kernel_name, source, options);

        // Tier 1: In-memory hot cache hit.
        if let Some(hsaco) = self.entries.get(&key) {
            return Ok((hsaco.clone(), 0, HsacoCacheHit::Memory));
        }

        // Tier 2: Persistent disk HSACO cache hit.
        let hsaco_path = self.disk_path_for_key(key);
        if let Ok(disk_hsaco) = fs::read(&hsaco_path) {
            if !disk_hsaco.is_empty() {
                self.entries.insert(key, disk_hsaco.clone());
                return Ok((disk_hsaco, 0, HsacoCacheHit::Disk));
            }
        }

        // Tier 3: Cold HIPRTC compile + atomic persist to disk and memory.
        let t0 = Instant::now();
        let hsaco = compiler.compile_to_hsaco(kernel_name, source, options)?;
        let elapsed_us = t0.elapsed().as_micros() as u64;

        write_file_atomic(&hsaco_path, &hsaco);

        self.entries.insert(key, hsaco.clone());
        Ok((hsaco, elapsed_us, HsacoCacheHit::Compiled))
    }

    /// Removes a single key from both the Tier-1 in-memory map and Tier-2 disk cache.
    pub fn evict_entry(&mut self, key: u64) {
        self.entries.remove(&key);
        let hsaco_path = self.disk_path_for_key(key);
        let _ = fs::remove_file(&hsaco_path);
    }

    /// Evicts any stale/corrupt cached entry, recompiles via HIPRTC, and persists atomically.
    pub fn recompile_and_store(
        &mut self,
        compiler: &HiprtcCompiler,
        kernel_name: &str,
        source: &str,
        options: &[&str],
    ) -> FireResult<(Vec<u8>, u64, HsacoCacheHit)> {
        let key = self.cache_key(kernel_name, source, options);
        self.evict_entry(key);
        let t0 = Instant::now();
        let hsaco = compiler.compile_to_hsaco(kernel_name, source, options)?;
        let elapsed_us = t0.elapsed().as_micros() as u64;

        let hsaco_path = self.disk_path_for_key(key);
        write_file_atomic(&hsaco_path, &hsaco);

        self.entries.insert(key, hsaco.clone());
        Ok((hsaco, elapsed_us, HsacoCacheHit::Compiled))
    }

    /// Clears only the Tier-1 in-memory `HashMap` (leaving `.hsaco` files intact on disk).
    pub fn clear_memory(&mut self) {
        self.entries.clear();
    }

    /// Clears both Tier-1 in-memory entries and Tier-2 `.hsaco` files on disk.
    pub fn clear(&mut self) {
        self.entries.clear();
        if self.cache_dir.exists() {
            let _ = fs::remove_dir_all(&self.cache_dir);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CStr;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static MOCK_COMPILE_CALLS: AtomicUsize = AtomicUsize::new(0);
    static MOCK_DESTROY_CALLS: AtomicUsize = AtomicUsize::new(0);

    const MOCK_HSACO: &[u8] = b"\x7fELF\x02\x01\x01\x40HSACO_MOCK_CODE_OBJECT_V1";
    const MOCK_ERR_LOG: &[u8] = b"mock.hip(1): error: invalid HIP kernel token\0";

    unsafe extern "C" fn mock_hiprtc_create(
        prog: *mut HiprtcProgram,
        src: *const c_char,
        _name: *const c_char,
        _num_headers: c_int,
        _headers: *const *const c_char,
        _include_names: *const *const c_char,
    ) -> HiprtcResult {
        if prog.is_null() || src.is_null() {
            return 5;
        }
        // SAFETY: `src` is a valid NUL-terminated CString created by `compile_to_hsaco`.
        let src_str = unsafe { CStr::from_ptr(src) }.to_string_lossy();
        let tag = if src_str.contains("FAIL_COMPILE") {
            0x2usize
        } else {
            0x1usize
        };
        // SAFETY: Checked non-null.
        unsafe { *prog = tag as HiprtcProgram };
        HIPRTC_SUCCESS
    }

    unsafe extern "C" fn mock_hiprtc_compile(
        prog: HiprtcProgram,
        _num_options: c_int,
        _options: *const *const c_char,
    ) -> HiprtcResult {
        MOCK_COMPILE_CALLS.fetch_add(1, Ordering::Relaxed);
        if (prog as usize) == 0x2 {
            6 // HIPRTC_ERROR_COMPILATION
        } else {
            HIPRTC_SUCCESS
        }
    }

    unsafe extern "C" fn mock_hiprtc_get_code_size(
        prog: HiprtcProgram,
        code_size_ret: *mut usize,
    ) -> HiprtcResult {
        if prog.is_null() || code_size_ret.is_null() {
            return 5;
        }
        // SAFETY: Checked non-null.
        unsafe { *code_size_ret = MOCK_HSACO.len() };
        HIPRTC_SUCCESS
    }

    unsafe extern "C" fn mock_hiprtc_get_code(
        prog: HiprtcProgram,
        code: *mut c_char,
    ) -> HiprtcResult {
        if prog.is_null() || code.is_null() {
            return 5;
        }
        // SAFETY: Caller allocated `MOCK_HSACO.len()` bytes returned by `mock_hiprtc_get_code_size`.
        unsafe {
            ptr::copy_nonoverlapping(MOCK_HSACO.as_ptr(), code.cast::<u8>(), MOCK_HSACO.len());
        }
        HIPRTC_SUCCESS
    }

    unsafe extern "C" fn mock_hiprtc_get_log_size(
        prog: HiprtcProgram,
        log_size_ret: *mut usize,
    ) -> HiprtcResult {
        if prog.is_null() || log_size_ret.is_null() {
            return 5;
        }
        // SAFETY: Checked non-null.
        unsafe { *log_size_ret = MOCK_ERR_LOG.len() };
        HIPRTC_SUCCESS
    }

    unsafe extern "C" fn mock_hiprtc_get_log(
        prog: HiprtcProgram,
        log: *mut c_char,
    ) -> HiprtcResult {
        if prog.is_null() || log.is_null() {
            return 5;
        }
        // SAFETY: Caller allocated `MOCK_ERR_LOG.len()` bytes returned by `mock_hiprtc_get_log_size`.
        unsafe {
            ptr::copy_nonoverlapping(MOCK_ERR_LOG.as_ptr(), log.cast::<u8>(), MOCK_ERR_LOG.len());
        }
        HIPRTC_SUCCESS
    }

    unsafe extern "C" fn mock_hiprtc_destroy(prog: *mut HiprtcProgram) -> HiprtcResult {
        if prog.is_null() {
            return 5;
        }
        MOCK_DESTROY_CALLS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: Checked non-null.
        unsafe { *prog = ptr::null_mut() };
        HIPRTC_SUCCESS
    }

    fn mock_hiprtc_compiler() -> HiprtcCompiler {
        HiprtcCompiler::from_symbols(HiprtcSymbols {
            hiprtc_create_program: mock_hiprtc_create,
            hiprtc_compile_program: mock_hiprtc_compile,
            hiprtc_get_code_size: mock_hiprtc_get_code_size,
            hiprtc_get_code: mock_hiprtc_get_code,
            hiprtc_get_program_log_size: mock_hiprtc_get_log_size,
            hiprtc_get_program_log: mock_hiprtc_get_log,
            hiprtc_destroy_program: mock_hiprtc_destroy,
        })
    }

    #[test]
    fn missing_hiprtc_library_returns_backend_unavailable() {
        let res = HiprtcCompiler::try_load_from_candidates(&[
            "__fire_missing_hiprtc_0__.dll",
            "__fire_missing_libhiprtc_1__.so.6",
        ]);
        assert!(matches!(res, Err(FireError::BackendUnavailable(_))));
    }

    #[test]
    fn mock_hiprtc_compiles_and_hits_memory_and_disk_hsaco_cache() {
        let compiler = mock_hiprtc_compiler();
        let cache_dir =
            std::env::temp_dir().join(format!("fire_hiprtc_hsaco_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&cache_dir);

        let src = r#"extern "C" __global__ void fire_mock_hip_kernel(float* x) { x[0] = 1.0f; }"#;
        let opts = ["--offload-arch=gfx942"];

        let compiles_before = MOCK_COMPILE_CALLS.load(Ordering::Relaxed);
        let destroys_before = MOCK_DESTROY_CALLS.load(Ordering::Relaxed);

        let mut cache = HsacoCache::with_dir(cache_dir.clone(), "MockMI300X|60241133");

        // 1) Cold compile -> invokes HIPRTC once and writes `<hash>.hsaco` atomically to disk.
        let (hsaco1, _, tier1) = cache
            .get_or_compile(&compiler, "fire_mock_hip_kernel", src, &opts)
            .expect("cold mock HIPRTC compile must succeed");
        assert_eq!(tier1, HsacoCacheHit::Compiled);
        assert!(!tier1.is_hit());
        assert_eq!(hsaco1, MOCK_HSACO);
        assert_eq!(
            MOCK_COMPILE_CALLS.load(Ordering::Relaxed),
            compiles_before + 1
        );
        assert_eq!(
            MOCK_DESTROY_CALLS.load(Ordering::Relaxed),
            destroys_before + 1
        );

        let key = cache.cache_key("fire_mock_hip_kernel", src, &opts);
        let disk_file = cache.disk_path_for_key(key);
        assert!(
            disk_file.exists(),
            "HSACO disk cache file must exist on disk"
        );
        assert_eq!(
            disk_file.extension().and_then(|e| e.to_str()),
            Some("hsaco")
        );

        // Atomic write must leave zero `.tmp` residue files behind.
        let leftover_tmp = fs::read_dir(&cache_dir)
            .expect("read cache_dir")
            .filter_map(Result::ok)
            .any(|e| e.file_name().to_string_lossy().ends_with(".tmp"));
        assert!(!leftover_tmp, "atomic HSACO write must leave no .tmp files");

        // 2) Tier 1 in-memory hit -> zero additional HIPRTC calls.
        let (hsaco2, _, tier2) = cache
            .get_or_compile(&compiler, "fire_mock_hip_kernel", src, &opts)
            .expect("memory cache hit must succeed");
        assert_eq!(tier2, HsacoCacheHit::Memory);
        assert!(tier2.is_hit());
        assert_eq!(hsaco2, MOCK_HSACO);
        assert_eq!(
            MOCK_COMPILE_CALLS.load(Ordering::Relaxed),
            compiles_before + 1
        );

        // 3) Tier 2 disk cache hit simulating process restart.
        let mut restarted_cache = HsacoCache::with_dir(cache_dir.clone(), "MockMI300X|60241133");
        let (hsaco3, _, tier3) = restarted_cache
            .get_or_compile(&compiler, "fire_mock_hip_kernel", src, &opts)
            .expect("disk HSACO cache hit must succeed");
        assert_eq!(tier3, HsacoCacheHit::Disk);
        assert!(tier3.is_hit());
        assert_eq!(hsaco3, MOCK_HSACO);
        assert_eq!(
            MOCK_COMPILE_CALLS.load(Ordering::Relaxed),
            compiles_before + 1
        );

        // 4) Full clear evicts both RAM and disk `.hsaco`, forcing a fresh compile.
        restarted_cache.clear();
        assert!(
            !disk_file.exists(),
            "clear() must delete cached .hsaco files"
        );
        let (_, _, tier4) = restarted_cache
            .get_or_compile(&compiler, "fire_mock_hip_kernel", src, &opts)
            .expect("recompile after clear must succeed");
        assert_eq!(tier4, HsacoCacheHit::Compiled);
        assert_eq!(
            MOCK_COMPILE_CALLS.load(Ordering::Relaxed),
            compiles_before + 2
        );

        let _ = fs::remove_dir_all(&cache_dir);
    }

    #[test]
    fn mock_hiprtc_compile_failure_reports_log_and_destroys_program() {
        static FAIL_DESTROY_CALLS: AtomicUsize = AtomicUsize::new(0);

        unsafe extern "C" fn fail_hiprtc_compile(
            _prog: HiprtcProgram,
            _num_options: c_int,
            _options: *const *const c_char,
        ) -> HiprtcResult {
            6 // HIPRTC_ERROR_COMPILATION
        }

        unsafe extern "C" fn fail_hiprtc_destroy(prog: *mut HiprtcProgram) -> HiprtcResult {
            if prog.is_null() {
                return 5;
            }
            FAIL_DESTROY_CALLS.fetch_add(1, Ordering::Relaxed);
            // SAFETY: Checked non-null.
            unsafe { *prog = ptr::null_mut() };
            HIPRTC_SUCCESS
        }

        let compiler = HiprtcCompiler::from_symbols(HiprtcSymbols {
            hiprtc_create_program: mock_hiprtc_create,
            hiprtc_compile_program: fail_hiprtc_compile,
            hiprtc_get_code_size: mock_hiprtc_get_code_size,
            hiprtc_get_code: mock_hiprtc_get_code,
            hiprtc_get_program_log_size: mock_hiprtc_get_log_size,
            hiprtc_get_program_log: mock_hiprtc_get_log,
            hiprtc_destroy_program: fail_hiprtc_destroy,
        });
        let destroys_before = FAIL_DESTROY_CALLS.load(Ordering::Relaxed);

        let err = compiler
            .compile_to_hsaco("broken_hip_kernel", "FAIL_COMPILE invalid hip syntax", &[])
            .expect_err("mock compile error must propagate");
        match err {
            FireError::BackendError(msg) => {
                assert!(
                    msg.contains("invalid HIP kernel token"),
                    "expected HIPRTC log in error message, got: {msg}"
                );
            }
            other => panic!("expected BackendError, got {other:?}"),
        }
        assert_eq!(
            FAIL_DESTROY_CALLS.load(Ordering::Relaxed),
            destroys_before + 1,
            "program handle must be destroyed even on compile failure"
        );
    }
}
