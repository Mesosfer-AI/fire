//! Runtime-loaded NVIDIA NVRTC (`nvrtc64_120_0.dll` / `libnvrtc.so.12` / `libnvrtc.so`) PTX
//! compiler and two-tier PTX cache (in-memory `HashMap` + `.fire_cache/cuda/<hash>.ptx` on disk).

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

/// NVRTC status code (`nvrtcResult`); `0` (`NVRTC_SUCCESS`) indicates success.
pub type NvrtcResult = c_int;

/// Opaque NVRTC program handle (`nvrtcProgram`).
pub type NvrtcProgram = *mut c_void;

/// NVRTC success status (`NVRTC_SUCCESS`).
pub const NVRTC_SUCCESS: NvrtcResult = 0;

/// NVRTC invalid compiler option status (`NVRTC_ERROR_INVALID_OPTION`).
pub const NVRTC_ERROR_INVALID_OPTION: NvrtcResult = 5;

/// Default relative directory for persisted NVRTC PTX files.
pub const CUDA_DISK_CACHE_REL_DIR: &str = ".fire_cache/cuda";

// --- NVRTC C-ABI function pointer signatures ---

pub type FnNvrtcCreateProgram = unsafe extern "C" fn(
    prog: *mut NvrtcProgram,
    src: *const c_char,
    name: *const c_char,
    num_headers: c_int,
    headers: *const *const c_char,
    include_names: *const *const c_char,
) -> NvrtcResult;

pub type FnNvrtcCompileProgram = unsafe extern "C" fn(
    prog: NvrtcProgram,
    num_options: c_int,
    options: *const *const c_char,
) -> NvrtcResult;

pub type FnNvrtcGetPtxSize =
    unsafe extern "C" fn(prog: NvrtcProgram, ptx_size_ret: *mut usize) -> NvrtcResult;

pub type FnNvrtcGetPtx = unsafe extern "C" fn(prog: NvrtcProgram, ptx: *mut c_char) -> NvrtcResult;

pub type FnNvrtcGetProgramLogSize =
    unsafe extern "C" fn(prog: NvrtcProgram, log_size_ret: *mut usize) -> NvrtcResult;

pub type FnNvrtcGetProgramLog =
    unsafe extern "C" fn(prog: NvrtcProgram, log: *mut c_char) -> NvrtcResult;

pub type FnNvrtcDestroyProgram = unsafe extern "C" fn(prog: *mut NvrtcProgram) -> NvrtcResult;

/// Injectable NVRTC C-ABI symbol table so compilation and caching can be tested without NVIDIA hardware.
#[derive(Clone, Copy)]
pub struct NvrtcSymbols {
    pub nvrtc_create_program: FnNvrtcCreateProgram,
    pub nvrtc_compile_program: FnNvrtcCompileProgram,
    pub nvrtc_get_ptx_size: FnNvrtcGetPtxSize,
    pub nvrtc_get_ptx: FnNvrtcGetPtx,
    pub nvrtc_get_program_log_size: FnNvrtcGetProgramLogSize,
    pub nvrtc_get_program_log: FnNvrtcGetProgramLog,
    pub nvrtc_destroy_program: FnNvrtcDestroyProgram,
}

impl fmt::Debug for NvrtcSymbols {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NvrtcSymbols").finish()
    }
}

/// Returns platform-standard NVIDIA NVRTC shared library filenames.
pub fn nvrtc_library_candidates() -> &'static [&'static str] {
    #[cfg(target_os = "windows")]
    {
        &[
            "nvrtc64_120_0.dll",
            "nvrtc64_120.dll",
            "nvrtc64_130_0.dll",
            "nvrtc64_112_0.dll",
            "nvrtc.dll",
        ]
    }
    #[cfg(target_os = "linux")]
    {
        &[
            "libnvrtc.so.12",
            "libnvrtc.so.13",
            "libnvrtc.so.11.2",
            "libnvrtc.so",
        ]
    }
    #[cfg(target_os = "macos")]
    {
        &["libnvrtc.dylib"]
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
    {
        &["libnvrtc.so.12", "libnvrtc.so"]
    }
}

macro_rules! load_nvrtc_sym {
    ($lib:expr, $name:literal, $ty:ty) => {{
        // SAFETY: `$name` is a NUL-terminated NVRTC C symbol matching signature `$ty`.
        // `Option<$ty>` + `lift_option` safely rejects null addresses.
        unsafe { $lib.get::<Option<$ty>>($name) }
            .ok()
            .and_then(libloading::Symbol::lift_option)
            .map(|sym| *sym)
            .ok_or_else(|| {
                FireError::BackendUnavailable(format!(
                    "Required NVRTC symbol '{}' is missing",
                    String::from_utf8_lossy($name).trim_end_matches('\0')
                ))
            })?
    }};
}

/// Dynamically loaded NVRTC runtime compiler keeping the shared library alive.
pub struct NvrtcCompiler {
    symbols: NvrtcSymbols,
    _lib: Option<Library>,
    _builtins_lib: Option<Library>,
    detected_major: Option<u32>,
}

impl fmt::Debug for NvrtcCompiler {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NvrtcCompiler")
            .field("dynamic_lib_loaded", &self._lib.is_some())
            .field("detected_major", &self.detected_major)
            .finish()
    }
}

/// RAII guard ensuring `nvrtcDestroyProgram` runs on every exit path.
struct NvrtcProgramGuard {
    prog: NvrtcProgram,
    destroy: FnNvrtcDestroyProgram,
}

impl Drop for NvrtcProgramGuard {
    fn drop(&mut self) {
        if !self.prog.is_null() {
            // SAFETY: `self.prog` was created by `nvrtcCreateProgram` and is destroyed once here.
            unsafe {
                let _ = (self.destroy)(&mut self.prog);
            }
        }
    }
}

impl NvrtcCompiler {
    fn resolve_symbols(lib: &Library) -> FireResult<NvrtcSymbols> {
        Ok(NvrtcSymbols {
            nvrtc_create_program: load_nvrtc_sym!(
                lib,
                b"nvrtcCreateProgram\0",
                FnNvrtcCreateProgram
            ),
            nvrtc_compile_program: load_nvrtc_sym!(
                lib,
                b"nvrtcCompileProgram\0",
                FnNvrtcCompileProgram
            ),
            nvrtc_get_ptx_size: load_nvrtc_sym!(lib, b"nvrtcGetPTXSize\0", FnNvrtcGetPtxSize),
            nvrtc_get_ptx: load_nvrtc_sym!(lib, b"nvrtcGetPTX\0", FnNvrtcGetPtx),
            nvrtc_get_program_log_size: load_nvrtc_sym!(
                lib,
                b"nvrtcGetProgramLogSize\0",
                FnNvrtcGetProgramLogSize
            ),
            nvrtc_get_program_log: load_nvrtc_sym!(
                lib,
                b"nvrtcGetProgramLog\0",
                FnNvrtcGetProgramLog
            ),
            nvrtc_destroy_program: load_nvrtc_sym!(
                lib,
                b"nvrtcDestroyProgram\0",
                FnNvrtcDestroyProgram
            ),
        })
    }

    /// Dynamically loads NVRTC using tiered CUDA library discovery and resolves all 7 symbols.
    pub fn try_load() -> FireResult<Self> {
        let Some(loaded) = crate::cuda::lib_discovery::load_cuda_library_tiered(
            nvrtc_library_candidates(),
            None,
            crate::cuda::lib_discovery::CudaCompanionKind::NvrtcBuiltins,
        ) else {
            return Err(FireError::BackendUnavailable(
                "NVRTC library (nvrtc64_120_0.dll / libnvrtc.so.12 / libnvrtc.so) is not available"
                    .into(),
            ));
        };
        let symbols = Self::resolve_symbols(&loaded.lib)?;
        Ok(Self {
            symbols,
            _lib: Some(loaded.lib),
            _builtins_lib: loaded.companion,
            detected_major: loaded.detected_major,
        })
    }

    /// Dynamically loads NVRTC from `candidates` and resolves all 7 required symbols.
    pub fn try_load_from_candidates(candidates: &[&str]) -> FireResult<Self> {
        let mut loaded = None;
        for name in candidates {
            // SAFETY: Loading standard NVIDIA NVRTC shared library by filename; failure returns
            // `BackendUnavailable` cleanly.
            if let Ok(lib) = unsafe { Library::new(name) } {
                loaded = Some((lib, crate::cuda::lib_discovery::detect_cuda_major(name)));
                break;
            }
        }
        let Some((lib, detected_major)) = loaded else {
            return Err(FireError::BackendUnavailable(
                "NVRTC library (nvrtc64_120_0.dll / libnvrtc.so.12 / libnvrtc.so) is not available"
                    .into(),
            ));
        };

        let symbols = Self::resolve_symbols(&lib)?;

        Ok(Self {
            symbols,
            _lib: Some(lib),
            _builtins_lib: None,
            detected_major,
        })
    }

    /// Constructs an [`NvrtcCompiler`] from an injected [`NvrtcSymbols`] table (for unit tests).
    pub fn from_symbols(symbols: NvrtcSymbols) -> Self {
        Self {
            symbols,
            _lib: None,
            _builtins_lib: None,
            detected_major: None,
        }
    }

    /// Returns the CUDA major version detected from the loaded NVRTC library, if known.
    #[inline]
    pub fn detected_major(&self) -> Option<u32> {
        self.detected_major
    }

    /// Compiles CUDA C++ `source` into a NUL-terminated PTX byte buffer.
    pub fn compile_to_ptx(
        &self,
        name: &str,
        source: &str,
        options: &[&str],
    ) -> FireResult<Vec<u8>> {
        let c_name = CString::new(name).map_err(|e| {
            FireError::InvalidArgument(format!("Invalid NVRTC program name '{name}': {e}"))
        })?;
        let c_src = CString::new(source).map_err(|e| {
            FireError::InvalidArgument(format!("NVRTC source contains interior NUL byte: {e}"))
        })?;

        match self.compile_once(name, &c_name, &c_src, options) {
            Ok(ptx) => Ok(ptx),
            Err((Some(NVRTC_ERROR_INVALID_OPTION), first_err)) => {
                const ARCH_PREFIX: &str = "--gpu-architecture=compute_";
                const FALLBACK_ARCHS: [u32; 3] = [90, 80, 75];

                let arch_match = options.iter().enumerate().find_map(|(idx, opt)| {
                    opt.strip_prefix(ARCH_PREFIX)
                        .and_then(|num| num.parse::<u32>().ok())
                        .map(|arch| (idx, arch))
                });
                let Some((arch_idx, requested_arch)) = arch_match else {
                    return Err(first_err);
                };

                for fallback_arch in FALLBACK_ARCHS {
                    if !(75..requested_arch).contains(&fallback_arch) {
                        continue;
                    }
                    let fallback_flag = format!("{ARCH_PREFIX}{fallback_arch}");
                    let mut retry_opts = options.to_vec();
                    retry_opts[arch_idx] = fallback_flag.as_str();
                    match self.compile_once(name, &c_name, &c_src, &retry_opts) {
                        Ok(ptx) => return Ok(ptx),
                        Err((Some(NVRTC_ERROR_INVALID_OPTION), _)) => continue,
                        Err((_, other_err)) => return Err(other_err),
                    }
                }
                Err(first_err)
            }
            Err((_, err)) => Err(err),
        }
    }

    fn compile_once(
        &self,
        name: &str,
        c_name: &CString,
        c_src: &CString,
        options: &[&str],
    ) -> Result<Vec<u8>, (Option<NvrtcResult>, FireError)> {
        let mut c_opts = Vec::with_capacity(options.len());
        for &opt in options {
            c_opts.push(CString::new(opt).map_err(|e| {
                (
                    None,
                    FireError::InvalidArgument(format!("Invalid NVRTC option '{opt}': {e}")),
                )
            })?);
        }
        let opt_ptrs: Vec<*const c_char> = c_opts.iter().map(|s| s.as_ptr()).collect();
        let num_opts = c_int::try_from(opt_ptrs.len()).map_err(|_| {
            (
                None,
                FireError::InvalidArgument("Too many NVRTC compiler options".into()),
            )
        })?;

        let mut prog: NvrtcProgram = ptr::null_mut();
        // SAFETY: `c_src` and `c_name` are valid NUL-terminated C strings alive for the call;
        // `num_headers == 0` with null header/include arrays adheres to the NVRTC API contract.
        let create_st = unsafe {
            (self.symbols.nvrtc_create_program)(
                &mut prog,
                c_src.as_ptr(),
                c_name.as_ptr(),
                0,
                ptr::null(),
                ptr::null(),
            )
        };
        if create_st != NVRTC_SUCCESS || prog.is_null() {
            return Err((
                None,
                FireError::BackendError(format!(
                    "nvrtcCreateProgram('{name}') failed with nvrtcResult {create_st}"
                )),
            ));
        }

        let guard = NvrtcProgramGuard {
            prog,
            destroy: self.symbols.nvrtc_destroy_program,
        };

        let opts_ptr = if opt_ptrs.is_empty() {
            ptr::null()
        } else {
            opt_ptrs.as_ptr()
        };
        // SAFETY: `guard.prog` is a valid NVRTC program handle and `opts_ptr` points to `num_opts`
        // valid NUL-terminated option strings (or is null when `num_opts == 0`).
        let compile_st =
            unsafe { (self.symbols.nvrtc_compile_program)(guard.prog, num_opts, opts_ptr) };
        if compile_st != NVRTC_SUCCESS {
            let log = self.fetch_program_log(guard.prog);
            return Err((
                Some(compile_st),
                FireError::BackendError(format!(
                    "NVRTC compilation failed for '{name}' (code {compile_st}): {log}"
                )),
            ));
        }

        let mut ptx_size: usize = 0;
        // SAFETY: `guard.prog` compiled successfully and `&mut ptx_size` is a valid output slot.
        let size_st = unsafe { (self.symbols.nvrtc_get_ptx_size)(guard.prog, &mut ptx_size) };
        if size_st != NVRTC_SUCCESS || ptx_size == 0 {
            return Err((
                None,
                FireError::BackendError(format!(
                    "nvrtcGetPTXSize('{name}') failed with nvrtcResult {size_st} (size={ptx_size})"
                )),
            ));
        }

        let mut ptx = vec![0u8; ptx_size];
        // SAFETY: `ptx` has exact writable capacity `ptx_size` reported by `nvrtcGetPTXSize`.
        let get_st =
            unsafe { (self.symbols.nvrtc_get_ptx)(guard.prog, ptx.as_mut_ptr().cast::<c_char>()) };
        if get_st != NVRTC_SUCCESS {
            return Err((
                None,
                FireError::BackendError(format!(
                    "nvrtcGetPTX('{name}') failed with nvrtcResult {get_st}"
                )),
            ));
        }

        // `cuModuleLoadData` requires PTX text images to be NUL-terminated.
        if ptx.last().copied() != Some(0) {
            ptx.push(0);
        }

        Ok(ptx)
    }

    fn fetch_program_log(&self, prog: NvrtcProgram) -> String {
        let mut log_size: usize = 0;
        // SAFETY: `prog` is a valid NVRTC program handle and `&mut log_size` is valid.
        let sz_st = unsafe { (self.symbols.nvrtc_get_program_log_size)(prog, &mut log_size) };
        if sz_st != NVRTC_SUCCESS || log_size == 0 {
            return String::from("<no NVRTC compile log>");
        }
        let mut buf = vec![0u8; log_size];
        // SAFETY: `buf` has exact writable size `log_size` returned by `nvrtcGetProgramLogSize`.
        let st = unsafe {
            (self.symbols.nvrtc_get_program_log)(prog, buf.as_mut_ptr().cast::<c_char>())
        };
        if st != NVRTC_SUCCESS {
            return String::from("<failed to read NVRTC compile log>");
        }
        String::from_utf8_lossy(&buf)
            .trim_end_matches('\0')
            .trim()
            .to_string()
    }
}

/// Which cache tier satisfied a [`PtxCache::get_or_compile`] request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PtxCacheHit {
    /// Served directly from the in-memory `HashMap`.
    Memory,
    /// Loaded from `.fire_cache/cuda/<hash>.ptx` on disk without invoking NVRTC.
    Disk,
    /// Cold-compiled via NVRTC and persisted to both memory and disk caches.
    Compiled,
}

impl PtxCacheHit {
    /// Returns `true` for either a Tier-1 memory hit or a Tier-2 disk hit.
    #[inline]
    pub const fn is_hit(self) -> bool {
        matches!(self, Self::Memory | Self::Disk)
    }
}

/// Deterministic 64-bit FNV-1a hash stable across process restarts for disk PTX caching.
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

/// Monotonic counter ensuring unique temp filenames for atomic `.ptx` cache writes.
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
        .unwrap_or("cache.ptx");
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

/// Removes persisted CUDA PTX files under `.fire_cache/cuda/` (best-effort).
pub fn clear_disk_cache_dir() {
    let dir = PathBuf::from(CUDA_DISK_CACHE_REL_DIR);
    if dir.exists() {
        let _ = fs::remove_dir_all(&dir);
    }
}

/// Two-tier compiled CUDA PTX cache (in-memory `HashMap` + `.fire_cache/cuda/<hash>.ptx` disk cache).
#[derive(Debug)]
pub struct PtxCache {
    entries: HashMap<u64, Vec<u8>>,
    cache_dir: PathBuf,
    fingerprint: String,
}

impl PtxCache {
    /// Creates a new two-tier PTX cache writing persisted `.ptx` files to `.fire_cache/cuda/`.
    pub fn new(fingerprint: impl Into<String>) -> Self {
        Self::with_dir(PathBuf::from(CUDA_DISK_CACHE_REL_DIR), fingerprint)
    }

    /// Creates a two-tier PTX cache backed by a custom disk directory `cache_dir`.
    pub fn with_dir(cache_dir: PathBuf, fingerprint: impl Into<String>) -> Self {
        Self {
            entries: HashMap::new(),
            cache_dir,
            fingerprint: fingerprint.into(),
        }
    }

    /// Returns the disk directory used for `.ptx` cache files.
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

    /// Returns the on-disk `.ptx` path for `key`.
    pub fn disk_path_for_key(&self, key: u64) -> PathBuf {
        self.cache_dir.join(format!("{key:016x}.ptx"))
    }

    /// Returns `(ptx_bytes, elapsed_us, tier)` from memory cache, disk `.ptx` cache, or NVRTC cold compile.
    pub fn get_or_compile(
        &mut self,
        compiler: &NvrtcCompiler,
        kernel_name: &str,
        source: &str,
        options: &[&str],
    ) -> FireResult<(Vec<u8>, u64, PtxCacheHit)> {
        let key = self.cache_key(kernel_name, source, options);

        // Tier 1: In-memory hot cache hit.
        if let Some(ptx) = self.entries.get(&key) {
            return Ok((ptx.clone(), 0, PtxCacheHit::Memory));
        }

        // Tier 2: Persistent disk PTX cache hit.
        let ptx_path = self.disk_path_for_key(key);
        if let Ok(mut disk_ptx) = fs::read(&ptx_path) {
            if !disk_ptx.is_empty() {
                if disk_ptx.last().copied() != Some(0) {
                    disk_ptx.push(0);
                }
                self.entries.insert(key, disk_ptx.clone());
                return Ok((disk_ptx, 0, PtxCacheHit::Disk));
            }
        }

        // Tier 3: Cold NVRTC compile + persist atomically to disk and memory.
        let t0 = Instant::now();
        let ptx = compiler.compile_to_ptx(kernel_name, source, options)?;
        let elapsed_us = t0.elapsed().as_micros() as u64;

        write_file_atomic(&ptx_path, &ptx);

        self.entries.insert(key, ptx.clone());
        Ok((ptx, elapsed_us, PtxCacheHit::Compiled))
    }

    /// Removes a single key from both the Tier-1 in-memory map and Tier-2 disk cache.
    pub fn evict_entry(&mut self, key: u64) {
        self.entries.remove(&key);
        let ptx_path = self.disk_path_for_key(key);
        let _ = fs::remove_file(&ptx_path);
    }

    /// Evicts any stale/corrupt cached entry, recompiles via NVRTC, and persists atomically.
    pub fn recompile_and_store(
        &mut self,
        compiler: &NvrtcCompiler,
        kernel_name: &str,
        source: &str,
        options: &[&str],
    ) -> FireResult<(Vec<u8>, u64, PtxCacheHit)> {
        let key = self.cache_key(kernel_name, source, options);
        self.evict_entry(key);
        let t0 = Instant::now();
        let ptx = compiler.compile_to_ptx(kernel_name, source, options)?;
        let elapsed_us = t0.elapsed().as_micros() as u64;

        let ptx_path = self.disk_path_for_key(key);
        write_file_atomic(&ptx_path, &ptx);

        self.entries.insert(key, ptx.clone());
        Ok((ptx, elapsed_us, PtxCacheHit::Compiled))
    }

    /// Clears only the Tier-1 in-memory `HashMap` (leaving `.ptx` files intact on disk).
    pub fn clear_memory(&mut self) {
        self.entries.clear();
    }

    /// Clears both Tier-1 in-memory entries and Tier-2 `.ptx` files on disk.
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

    const MOCK_PTX: &[u8] = b".version 8.0\n.target sm_80\n.entry fire_mock_kernel() { ret; }\n\0";
    const MOCK_ERR_LOG: &[u8] = b"mock.cu(1): error: syntax error near token 'bad'\0";

    unsafe extern "C" fn mock_nvrtc_create(
        prog: *mut NvrtcProgram,
        src: *const c_char,
        _name: *const c_char,
        _num_headers: c_int,
        _headers: *const *const c_char,
        _include_names: *const *const c_char,
    ) -> NvrtcResult {
        if prog.is_null() || src.is_null() {
            return 5;
        }
        // Encode whether source contains "FAIL_COMPILE" in the dummy handle value.
        // SAFETY: `src` is non-null NUL-terminated CString created by `compile_to_ptx`.
        let src_str = unsafe { CStr::from_ptr(src) }.to_string_lossy();
        let tag = if src_str.contains("FAIL_COMPILE") {
            0x2usize
        } else {
            0x1usize
        };
        // SAFETY: `prog` was checked non-null.
        unsafe { *prog = tag as NvrtcProgram };
        NVRTC_SUCCESS
    }

    unsafe extern "C" fn mock_nvrtc_compile(
        prog: NvrtcProgram,
        _num_options: c_int,
        _options: *const *const c_char,
    ) -> NvrtcResult {
        MOCK_COMPILE_CALLS.fetch_add(1, Ordering::Relaxed);
        if (prog as usize) == 0x2 {
            6 // NVRTC_ERROR_COMPILATION
        } else {
            NVRTC_SUCCESS
        }
    }

    unsafe extern "C" fn mock_nvrtc_get_ptx_size(
        prog: NvrtcProgram,
        ptx_size_ret: *mut usize,
    ) -> NvrtcResult {
        if prog.is_null() || ptx_size_ret.is_null() {
            return 5;
        }
        // SAFETY: `ptx_size_ret` was checked non-null.
        unsafe { *ptx_size_ret = MOCK_PTX.len() };
        NVRTC_SUCCESS
    }

    unsafe extern "C" fn mock_nvrtc_get_ptx(prog: NvrtcProgram, ptx: *mut c_char) -> NvrtcResult {
        if prog.is_null() || ptx.is_null() {
            return 5;
        }
        // SAFETY: Caller allocated `MOCK_PTX.len()` bytes returned by `mock_nvrtc_get_ptx_size`.
        unsafe {
            ptr::copy_nonoverlapping(MOCK_PTX.as_ptr(), ptx.cast::<u8>(), MOCK_PTX.len());
        }
        NVRTC_SUCCESS
    }

    unsafe extern "C" fn mock_nvrtc_get_log_size(
        prog: NvrtcProgram,
        log_size_ret: *mut usize,
    ) -> NvrtcResult {
        if prog.is_null() || log_size_ret.is_null() {
            return 5;
        }
        // SAFETY: `log_size_ret` was checked non-null.
        unsafe { *log_size_ret = MOCK_ERR_LOG.len() };
        NVRTC_SUCCESS
    }

    unsafe extern "C" fn mock_nvrtc_get_log(prog: NvrtcProgram, log: *mut c_char) -> NvrtcResult {
        if prog.is_null() || log.is_null() {
            return 5;
        }
        // SAFETY: Caller allocated `MOCK_ERR_LOG.len()` bytes returned by `mock_nvrtc_get_log_size`.
        unsafe {
            ptr::copy_nonoverlapping(MOCK_ERR_LOG.as_ptr(), log.cast::<u8>(), MOCK_ERR_LOG.len());
        }
        NVRTC_SUCCESS
    }

    unsafe extern "C" fn mock_nvrtc_destroy(prog: *mut NvrtcProgram) -> NvrtcResult {
        if prog.is_null() {
            return 5;
        }
        MOCK_DESTROY_CALLS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: `prog` was checked non-null.
        unsafe { *prog = ptr::null_mut() };
        NVRTC_SUCCESS
    }

    fn mock_nvrtc_compiler() -> NvrtcCompiler {
        NvrtcCompiler::from_symbols(NvrtcSymbols {
            nvrtc_create_program: mock_nvrtc_create,
            nvrtc_compile_program: mock_nvrtc_compile,
            nvrtc_get_ptx_size: mock_nvrtc_get_ptx_size,
            nvrtc_get_ptx: mock_nvrtc_get_ptx,
            nvrtc_get_program_log_size: mock_nvrtc_get_log_size,
            nvrtc_get_program_log: mock_nvrtc_get_log,
            nvrtc_destroy_program: mock_nvrtc_destroy,
        })
    }

    #[test]
    fn missing_nvrtc_library_returns_backend_unavailable() {
        let res = NvrtcCompiler::try_load_from_candidates(&[
            "__fire_missing_nvrtc_0__.dll",
            "__fire_missing_libnvrtc_1__.so.12",
        ]);
        assert!(matches!(res, Err(FireError::BackendUnavailable(_))));
    }

    #[test]
    fn mock_nvrtc_compiles_and_hits_memory_and_disk_ptx_cache() {
        let compiler = mock_nvrtc_compiler();
        let cache_dir =
            std::env::temp_dir().join(format!("fire_nvrtc_ptx_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&cache_dir);

        let src = r#"extern "C" __global__ void fire_mock_kernel(float* x) { x[0] = 1.0f; }"#;
        let opts = ["--gpu-architecture=compute_80"];

        let compiles_before = MOCK_COMPILE_CALLS.load(Ordering::Relaxed);
        let destroys_before = MOCK_DESTROY_CALLS.load(Ordering::Relaxed);

        let mut cache = PtxCache::with_dir(cache_dir.clone(), "MockGPU|12040");

        // 1) Cold compile -> invokes NVRTC once and writes `<hash>.ptx` to disk.
        let (ptx1, _, tier1) = cache
            .get_or_compile(&compiler, "fire_mock_kernel", src, &opts)
            .expect("cold mock NVRTC compile must succeed");
        assert_eq!(tier1, PtxCacheHit::Compiled);
        assert!(!tier1.is_hit());
        assert_eq!(ptx1, MOCK_PTX);
        assert_eq!(
            MOCK_COMPILE_CALLS.load(Ordering::Relaxed),
            compiles_before + 1
        );
        assert_eq!(
            MOCK_DESTROY_CALLS.load(Ordering::Relaxed),
            destroys_before + 1
        );

        let key = cache.cache_key("fire_mock_kernel", src, &opts);
        let disk_file = cache.disk_path_for_key(key);
        assert!(disk_file.exists(), "PTX disk cache file must exist on disk");
        // Atomic write must leave zero `.tmp` residue files behind.
        let leftover_tmp = fs::read_dir(&cache_dir)
            .expect("read cache_dir")
            .filter_map(Result::ok)
            .any(|e| e.file_name().to_string_lossy().ends_with(".tmp"));
        assert!(!leftover_tmp, "atomic PTX write must leave no .tmp files");

        // 2) Tier 1 in-memory hit -> zero additional NVRTC calls.
        let (ptx2, _, tier2) = cache
            .get_or_compile(&compiler, "fire_mock_kernel", src, &opts)
            .expect("memory cache hit must succeed");
        assert_eq!(tier2, PtxCacheHit::Memory);
        assert!(tier2.is_hit());
        assert_eq!(ptx2, MOCK_PTX);
        assert_eq!(
            MOCK_COMPILE_CALLS.load(Ordering::Relaxed),
            compiles_before + 1
        );

        // 3) Tier 2 disk cache hit after clearing memory / simulating process restart.
        let mut restarted_cache = PtxCache::with_dir(cache_dir.clone(), "MockGPU|12040");
        let (ptx3, _, tier3) = restarted_cache
            .get_or_compile(&compiler, "fire_mock_kernel", src, &opts)
            .expect("disk PTX cache hit must succeed");
        assert_eq!(tier3, PtxCacheHit::Disk);
        assert!(tier3.is_hit());
        assert_eq!(ptx3, MOCK_PTX);
        assert_eq!(
            MOCK_COMPILE_CALLS.load(Ordering::Relaxed),
            compiles_before + 1
        );

        // 4) Full clear evicts both RAM and disk `.ptx`, forcing a fresh compile.
        restarted_cache.clear();
        assert!(!disk_file.exists(), "clear() must delete cached .ptx files");
        let (_, _, tier4) = restarted_cache
            .get_or_compile(&compiler, "fire_mock_kernel", src, &opts)
            .expect("recompile after clear must succeed");
        assert_eq!(tier4, PtxCacheHit::Compiled);
        assert_eq!(
            MOCK_COMPILE_CALLS.load(Ordering::Relaxed),
            compiles_before + 2
        );

        let _ = fs::remove_dir_all(&cache_dir);
    }

    #[test]
    fn mock_nvrtc_compile_failure_reports_log_and_destroys_program() {
        static FAIL_DESTROY_CALLS: AtomicUsize = AtomicUsize::new(0);

        unsafe extern "C" fn fail_nvrtc_compile(
            _prog: NvrtcProgram,
            _num_options: c_int,
            _options: *const *const c_char,
        ) -> NvrtcResult {
            6 // NVRTC_ERROR_COMPILATION
        }

        unsafe extern "C" fn fail_nvrtc_destroy(prog: *mut NvrtcProgram) -> NvrtcResult {
            if prog.is_null() {
                return 5;
            }
            FAIL_DESTROY_CALLS.fetch_add(1, Ordering::Relaxed);
            // SAFETY: `prog` was checked non-null.
            unsafe { *prog = ptr::null_mut() };
            NVRTC_SUCCESS
        }

        let compiler = NvrtcCompiler::from_symbols(NvrtcSymbols {
            nvrtc_create_program: mock_nvrtc_create,
            nvrtc_compile_program: fail_nvrtc_compile,
            nvrtc_get_ptx_size: mock_nvrtc_get_ptx_size,
            nvrtc_get_ptx: mock_nvrtc_get_ptx,
            nvrtc_get_program_log_size: mock_nvrtc_get_log_size,
            nvrtc_get_program_log: mock_nvrtc_get_log,
            nvrtc_destroy_program: fail_nvrtc_destroy,
        });
        let destroys_before = FAIL_DESTROY_CALLS.load(Ordering::Relaxed);

        let err = compiler
            .compile_to_ptx("broken_kernel", "FAIL_COMPILE invalid cuda syntax", &[])
            .expect_err("mock compile error must propagate");
        match err {
            FireError::BackendError(msg) => {
                assert!(
                    msg.contains("syntax error near token 'bad'"),
                    "expected NVRTC log in error message, got: {msg}"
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
