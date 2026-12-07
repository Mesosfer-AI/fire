//! Two-tier OpenCL kernel cache: in-memory `HashMap` + persistent `.fire_cache/opencl/<hash>.bin` binary cache.

use std::collections::HashMap;
use std::ffi::CString;
use std::fs;
use std::mem::size_of;
use std::path::PathBuf;
use std::ptr;
use std::sync::Arc;
use std::time::Instant;

use fire_types::{FireError, FireResult};

use crate::igpu::ffi::{
    cl_check, ClInt, ClKernel, ClProgram, ClUint, CL_PROGRAM_BINARIES, CL_PROGRAM_BINARY_SIZES,
    CL_PROGRAM_BUILD_LOG, CL_PROGRAM_NUM_DEVICES, CL_SUCCESS,
};
use crate::igpu::pool::OpenClHandle;

const DISK_CACHE_REL_DIR: &str = ".fire_cache/opencl";

struct CachedProgram {
    program: ClProgram,
    kernel: ClKernel,
}

/// Deterministic 64-bit FNV-1a hash stable across process restarts for disk kernel caching.
pub(crate) fn fnv1a_64(parts: &[&str]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for part in parts {
        for &byte in part.as_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        // Field separator byte so concatenated parts never collide ambiguously.
        hash ^= 0xff;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// Removes persisted OpenCL binaries under `.fire_cache/opencl/` (best-effort for cold-compile benchmarking).
pub(crate) fn clear_disk_cache_dir() {
    let dir = PathBuf::from(DISK_CACHE_REL_DIR);
    if dir.exists() {
        let _ = fs::remove_dir_all(&dir);
    }
}

/// Two-tier compiled OpenCL program/kernel cache (RAM + disk binaries).
pub(crate) struct KernelCache {
    handle: Arc<OpenClHandle>,
    entries: HashMap<u64, CachedProgram>,
    cache_dir: PathBuf,
    fingerprint: String,
    build_options: Option<CString>,
}

// SAFETY: `KernelCache` is only accessed through a `Mutex` in `IgpuContext`; OpenCL program and
// kernel handles are valid across threads when externally synchronized.
unsafe impl Send for KernelCache {}

impl KernelCache {
    pub(crate) fn new(handle: Arc<OpenClHandle>) -> Self {
        let build_opts_raw = std::env::var("FIRE_OPENCL_BUILD_OPTIONS")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let build_options = build_opts_raw.as_deref().and_then(|s| CString::new(s).ok());
        let fingerprint = match build_opts_raw.as_deref() {
            Some(opts) => format!("{}|{}|{opts}", handle.device_name, handle.driver_version),
            None => format!("{}|{}", handle.device_name, handle.driver_version),
        };
        Self {
            handle,
            entries: HashMap::new(),
            cache_dir: PathBuf::from(DISK_CACHE_REL_DIR),
            fingerprint,
            build_options,
        }
    }

    /// Returns `(kernel, compile_us, cache_hit)` from memory cache, disk binary cache, or cold compile.
    pub(crate) fn get_or_build(
        &mut self,
        kernel_name: &str,
        source: &str,
    ) -> FireResult<(ClKernel, u64, bool)> {
        let key = fnv1a_64(&[&self.fingerprint, kernel_name, source]);

        // Tier 1: In-memory hot cache hit.
        if let Some(entry) = self.entries.get(&key) {
            return Ok((entry.kernel, 0, true));
        }

        let bin_path = self.cache_dir.join(format!("{key:016x}.bin"));

        // Tier 2: Persistent disk binary cache hit.
        if let Ok(binary) = fs::read(&bin_path) {
            if !binary.is_empty() {
                let t0 = Instant::now();
                if let Ok(cached) = self.build_from_binary(&binary, kernel_name) {
                    let elapsed_us = t0.elapsed().as_micros() as u64;
                    let kernel = cached.kernel;
                    self.entries.insert(key, cached);
                    return Ok((kernel, elapsed_us, true));
                }
            }
        }

        // Tier 3: Cold compile from OpenCL C source and save binary to disk.
        let t0 = Instant::now();
        let cached = self.build_from_source(source, kernel_name)?;
        let elapsed_us = t0.elapsed().as_micros() as u64;
        self.save_program_binary(cached.program, &bin_path);
        let kernel = cached.kernel;
        self.entries.insert(key, cached);
        Ok((kernel, elapsed_us, false))
    }

    /// Evicts every compiled program from RAM and clears `.fire_cache/opencl/` on disk.
    pub(crate) fn clear(&mut self) {
        self.release_entries();
        clear_disk_cache_dir();
    }

    fn build_from_binary(&self, binary: &[u8], kernel_name: &str) -> FireResult<CachedProgram> {
        let device = self.handle.device;
        let len = binary.len();
        let bin_ptr = binary.as_ptr();
        let mut bin_status: ClInt = 0;
        let mut err: ClInt = 0;

        // SAFETY: Single-device arrays `&device`, `&len`, `&bin_ptr` live across the synchronous call.
        let program = unsafe {
            (self.handle.lib.cl_create_program_with_binary)(
                self.handle.context,
                1,
                &device,
                &len,
                &bin_ptr,
                &mut bin_status,
                &mut err,
            )
        };
        cl_check(err, "clCreateProgramWithBinary")?;
        cl_check(bin_status, "clCreateProgramWithBinary(status)")?;
        if program.is_null() {
            return Err(FireError::BackendError(
                "clCreateProgramWithBinary returned null program".into(),
            ));
        }

        let opts_ptr = self
            .build_options
            .as_ref()
            .map_or(ptr::null(), |c| c.as_ptr());
        // SAFETY: `program` is valid, `&device` points to the target OpenCL device, and `opts_ptr`
        // is either null or a valid NUL-terminated CString borrowed for this synchronous call.
        let build_status = unsafe {
            (self.handle.lib.cl_build_program)(
                program,
                1,
                &device,
                opts_ptr,
                ptr::null(),
                ptr::null_mut(),
            )
        };
        if let Err(e) = cl_check(build_status, "clBuildProgram(binary)") {
            self.release_program(program);
            return Err(e);
        }

        let kernel = match self.create_kernel(program, kernel_name) {
            Ok(k) => k,
            Err(e) => {
                self.release_program(program);
                return Err(e);
            }
        };
        Ok(CachedProgram { program, kernel })
    }

    fn build_from_source(&self, source: &str, kernel_name: &str) -> FireResult<CachedProgram> {
        let src_ptr = source.as_ptr().cast();
        let src_len = source.len();
        let mut err: ClInt = 0;

        // SAFETY: `src_ptr` points to `src_len` UTF-8 ASCII OpenCL C bytes valid for this call.
        let program = unsafe {
            (self.handle.lib.cl_create_program_with_source)(
                self.handle.context,
                1,
                &src_ptr,
                &src_len,
                &mut err,
            )
        };
        cl_check(err, "clCreateProgramWithSource")?;
        if program.is_null() {
            return Err(FireError::BackendError(
                "clCreateProgramWithSource returned null program".into(),
            ));
        }

        let device = self.handle.device;
        let opts_ptr = self
            .build_options
            .as_ref()
            .map_or(ptr::null(), |c| c.as_ptr());
        // SAFETY: `program` and `&device` are valid OpenCL handles, and `opts_ptr` is either null
        // or a valid NUL-terminated CString borrowed for this synchronous call.
        let build_status = unsafe {
            (self.handle.lib.cl_build_program)(
                program,
                1,
                &device,
                opts_ptr,
                ptr::null(),
                ptr::null_mut(),
            )
        };
        if build_status != CL_SUCCESS {
            let log = self.fetch_build_log(program);
            self.release_program(program);
            return Err(FireError::BackendError(format!(
                "OpenCL build failed for '{kernel_name}' (code {build_status}): {log}"
            )));
        }

        let kernel = match self.create_kernel(program, kernel_name) {
            Ok(k) => k,
            Err(e) => {
                self.release_program(program);
                return Err(e);
            }
        };
        Ok(CachedProgram { program, kernel })
    }

    fn create_kernel(&self, program: ClProgram, kernel_name: &str) -> FireResult<ClKernel> {
        let cname = CString::new(kernel_name).map_err(|e| {
            FireError::InvalidArgument(format!("Invalid kernel name '{kernel_name}': {e}"))
        })?;
        let mut err: ClInt = 0;
        // SAFETY: `program` is successfully built and `cname` is a NUL-terminated ASCII C string.
        let kernel =
            unsafe { (self.handle.lib.cl_create_kernel)(program, cname.as_ptr(), &mut err) };
        cl_check(err, "clCreateKernel")?;
        if kernel.is_null() {
            return Err(FireError::BackendError(format!(
                "clCreateKernel('{kernel_name}') returned null handle"
            )));
        }
        Ok(kernel)
    }

    fn fetch_build_log(&self, program: ClProgram) -> String {
        let mut log_size: usize = 0;
        // SAFETY: Querying size of build log with null destination pointer.
        let st = unsafe {
            (self.handle.lib.cl_get_program_build_info)(
                program,
                self.handle.device,
                CL_PROGRAM_BUILD_LOG,
                0,
                ptr::null_mut(),
                &mut log_size,
            )
        };
        if st != CL_SUCCESS || log_size == 0 {
            return String::from("<no OpenCL build log>");
        }
        let mut buf = vec![0u8; log_size];
        // SAFETY: `buf` has exact size `log_size` returned by the driver.
        let st2 = unsafe {
            (self.handle.lib.cl_get_program_build_info)(
                program,
                self.handle.device,
                CL_PROGRAM_BUILD_LOG,
                log_size,
                buf.as_mut_ptr().cast(),
                ptr::null_mut(),
            )
        };
        if st2 != CL_SUCCESS {
            return String::from("<failed to read OpenCL build log>");
        }
        String::from_utf8_lossy(&buf)
            .trim_end_matches('\0')
            .trim()
            .to_string()
    }

    fn save_program_binary(&self, program: ClProgram, path: &PathBuf) {
        let mut num_devices: ClUint = 0;
        // SAFETY: Querying CL_PROGRAM_NUM_DEVICES into a `ClUint` buffer of matching size.
        let st = unsafe {
            (self.handle.lib.cl_get_program_info)(
                program,
                CL_PROGRAM_NUM_DEVICES,
                size_of::<ClUint>(),
                (&mut num_devices as *mut ClUint).cast(),
                ptr::null_mut(),
            )
        };
        if st != CL_SUCCESS || num_devices == 0 {
            return;
        }

        let mut sizes = vec![0usize; num_devices as usize];
        // SAFETY: `sizes` holds `num_devices` `usize` slots matching `CL_PROGRAM_BINARY_SIZES`.
        let st2 = unsafe {
            (self.handle.lib.cl_get_program_info)(
                program,
                CL_PROGRAM_BINARY_SIZES,
                sizes.len() * size_of::<usize>(),
                sizes.as_mut_ptr().cast(),
                ptr::null_mut(),
            )
        };
        if st2 != CL_SUCCESS {
            return;
        }

        let mut buffers: Vec<Vec<u8>> = sizes.iter().map(|&sz| vec![0u8; sz]).collect();
        let mut ptrs: Vec<*mut u8> = buffers
            .iter_mut()
            .map(|b| {
                if b.is_empty() {
                    ptr::null_mut()
                } else {
                    b.as_mut_ptr()
                }
            })
            .collect();
        // SAFETY: `ptrs` holds `num_devices` pointers to buffers sized per `sizes` for `CL_PROGRAM_BINARIES`.
        let st3 = unsafe {
            (self.handle.lib.cl_get_program_info)(
                program,
                CL_PROGRAM_BINARIES,
                ptrs.len() * size_of::<*mut u8>(),
                ptrs.as_mut_ptr().cast(),
                ptr::null_mut(),
            )
        };
        if st3 != CL_SUCCESS {
            return;
        }

        if let Some(bin) = buffers.into_iter().find(|b| !b.is_empty()) {
            let _ = fs::create_dir_all(&self.cache_dir);
            let _ = fs::write(path, &bin);
        }
    }

    fn release_program(&self, program: ClProgram) {
        if !program.is_null() {
            // SAFETY: `program` is owned and no longer referenced.
            unsafe {
                let _ = (self.handle.lib.cl_release_program)(program);
            }
        }
    }

    fn release_entries(&mut self) {
        for entry in std::mem::take(&mut self.entries).into_values() {
            if !entry.kernel.is_null() {
                // SAFETY: `entry.kernel` was created via `clCreateKernel` and is owned by `self`.
                unsafe {
                    let _ = (self.handle.lib.cl_release_kernel)(entry.kernel);
                }
            }
            self.release_program(entry.program);
        }
    }
}

impl Drop for KernelCache {
    fn drop(&mut self) {
        self.release_entries();
    }
}
