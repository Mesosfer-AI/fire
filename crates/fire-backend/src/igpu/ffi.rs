//! Dynamic OpenCL 1.2 / 3.0 FFI bindings loaded at runtime via `libloading`.

use std::ffi::{c_char, c_void};

use fire_types::{FireError, FireResult};
use libloading::Library;

pub type ClInt = i32;
pub type ClUint = u32;
pub type ClBool = u32;
pub type ClBitfield = u64;
pub type ClMemFlags = ClBitfield;
pub type ClDeviceType = ClBitfield;
pub type ClCommandQueueProperties = ClBitfield;
pub type ClQueueProperties = ClBitfield;

pub type ClPlatformId = *mut c_void;
pub type ClDeviceId = *mut c_void;
pub type ClContext = *mut c_void;
pub type ClCommandQueue = *mut c_void;
pub type ClMem = *mut c_void;
pub type ClProgram = *mut c_void;
pub type ClKernel = *mut c_void;
pub type ClEvent = *mut c_void;

pub const CL_SUCCESS: ClInt = 0;
pub const CL_FALSE: ClBool = 0;
pub const CL_TRUE: ClBool = 1;

pub const CL_DEVICE_TYPE_GPU: ClDeviceType = 1 << 2;
pub const CL_DEVICE_TYPE_ALL: ClDeviceType = 0xFFFF_FFFF;

pub const CL_DEVICE_MAX_WORK_GROUP_SIZE: ClUint = 0x1004;
pub const CL_DEVICE_NAME: ClUint = 0x102B;
pub const CL_DRIVER_VERSION: ClUint = 0x102D;
pub const CL_DEVICE_HOST_UNIFIED_MEMORY: ClUint = 0x1035;

pub const CL_MEM_READ_WRITE: ClMemFlags = 1 << 0;
pub const CL_MEM_ALLOC_HOST_PTR: ClMemFlags = 1 << 4;

pub const CL_PROGRAM_NUM_DEVICES: ClUint = 0x1162;
pub const CL_PROGRAM_BINARY_SIZES: ClUint = 0x1165;
pub const CL_PROGRAM_BINARIES: ClUint = 0x1166;
pub const CL_PROGRAM_BUILD_LOG: ClUint = 0x1183;

pub type FnClGetPlatformIDs =
    unsafe extern "system" fn(ClUint, *mut ClPlatformId, *mut ClUint) -> ClInt;
pub type FnClGetDeviceIDs = unsafe extern "system" fn(
    ClPlatformId,
    ClDeviceType,
    ClUint,
    *mut ClDeviceId,
    *mut ClUint,
) -> ClInt;
pub type FnClGetDeviceInfo =
    unsafe extern "system" fn(ClDeviceId, ClUint, usize, *mut c_void, *mut usize) -> ClInt;
pub type FnClCreateContext = unsafe extern "system" fn(
    *const isize,
    ClUint,
    *const ClDeviceId,
    *const c_void,
    *mut c_void,
    *mut ClInt,
) -> ClContext;
pub type FnClReleaseContext = unsafe extern "system" fn(ClContext) -> ClInt;
pub type FnClCreateCommandQueueWithProperties = unsafe extern "system" fn(
    ClContext,
    ClDeviceId,
    *const ClQueueProperties,
    *mut ClInt,
) -> ClCommandQueue;
pub type FnClCreateCommandQueue = unsafe extern "system" fn(
    ClContext,
    ClDeviceId,
    ClCommandQueueProperties,
    *mut ClInt,
) -> ClCommandQueue;
pub type FnClReleaseCommandQueue = unsafe extern "system" fn(ClCommandQueue) -> ClInt;
pub type FnClCreateBuffer =
    unsafe extern "system" fn(ClContext, ClMemFlags, usize, *mut c_void, *mut ClInt) -> ClMem;
pub type FnClReleaseMemObject = unsafe extern "system" fn(ClMem) -> ClInt;
pub type FnClEnqueueReadBuffer = unsafe extern "system" fn(
    ClCommandQueue,
    ClMem,
    ClBool,
    usize,
    usize,
    *mut c_void,
    ClUint,
    *const ClEvent,
    *mut ClEvent,
) -> ClInt;
pub type FnClEnqueueWriteBuffer = unsafe extern "system" fn(
    ClCommandQueue,
    ClMem,
    ClBool,
    usize,
    usize,
    *const c_void,
    ClUint,
    *const ClEvent,
    *mut ClEvent,
) -> ClInt;
pub type FnClEnqueueCopyBuffer = unsafe extern "system" fn(
    ClCommandQueue,
    ClMem,
    ClMem,
    usize,
    usize,
    usize,
    ClUint,
    *const ClEvent,
    *mut ClEvent,
) -> ClInt;
pub type FnClEnqueueFillBuffer = unsafe extern "system" fn(
    ClCommandQueue,
    ClMem,
    *const c_void,
    usize,
    usize,
    usize,
    ClUint,
    *const ClEvent,
    *mut ClEvent,
) -> ClInt;
pub type FnClCreateProgramWithSource = unsafe extern "system" fn(
    ClContext,
    ClUint,
    *const *const c_char,
    *const usize,
    *mut ClInt,
) -> ClProgram;
pub type FnClCreateProgramWithBinary = unsafe extern "system" fn(
    ClContext,
    ClUint,
    *const ClDeviceId,
    *const usize,
    *const *const u8,
    *mut ClInt,
    *mut ClInt,
) -> ClProgram;
pub type FnClBuildProgram = unsafe extern "system" fn(
    ClProgram,
    ClUint,
    *const ClDeviceId,
    *const c_char,
    *const c_void,
    *mut c_void,
) -> ClInt;
pub type FnClGetProgramInfo =
    unsafe extern "system" fn(ClProgram, ClUint, usize, *mut c_void, *mut usize) -> ClInt;
pub type FnClGetProgramBuildInfo = unsafe extern "system" fn(
    ClProgram,
    ClDeviceId,
    ClUint,
    usize,
    *mut c_void,
    *mut usize,
) -> ClInt;
pub type FnClReleaseProgram = unsafe extern "system" fn(ClProgram) -> ClInt;
pub type FnClCreateKernel =
    unsafe extern "system" fn(ClProgram, *const c_char, *mut ClInt) -> ClKernel;
pub type FnClReleaseKernel = unsafe extern "system" fn(ClKernel) -> ClInt;
pub type FnClSetKernelArg =
    unsafe extern "system" fn(ClKernel, ClUint, usize, *const c_void) -> ClInt;
pub type FnClEnqueueNDRangeKernel = unsafe extern "system" fn(
    ClCommandQueue,
    ClKernel,
    ClUint,
    *const usize,
    *const usize,
    *const usize,
    ClUint,
    *const ClEvent,
    *mut ClEvent,
) -> ClInt;
pub type FnClFinish = unsafe extern "system" fn(ClCommandQueue) -> ClInt;

/// Dynamically loaded OpenCL ICD function table keeping the shared library alive.
pub struct OpenClLib {
    pub cl_get_platform_ids: FnClGetPlatformIDs,
    pub cl_get_device_ids: FnClGetDeviceIDs,
    pub cl_get_device_info: FnClGetDeviceInfo,
    pub cl_create_context: FnClCreateContext,
    pub cl_release_context: FnClReleaseContext,
    pub cl_create_command_queue_with_properties: Option<FnClCreateCommandQueueWithProperties>,
    pub cl_create_command_queue: Option<FnClCreateCommandQueue>,
    pub cl_release_command_queue: FnClReleaseCommandQueue,
    pub cl_create_buffer: FnClCreateBuffer,
    pub cl_release_mem_object: FnClReleaseMemObject,
    pub cl_enqueue_read_buffer: FnClEnqueueReadBuffer,
    pub cl_enqueue_write_buffer: FnClEnqueueWriteBuffer,
    pub cl_enqueue_copy_buffer: FnClEnqueueCopyBuffer,
    pub cl_enqueue_fill_buffer: Option<FnClEnqueueFillBuffer>,
    pub cl_create_program_with_source: FnClCreateProgramWithSource,
    pub cl_create_program_with_binary: FnClCreateProgramWithBinary,
    pub cl_build_program: FnClBuildProgram,
    pub cl_get_program_info: FnClGetProgramInfo,
    pub cl_get_program_build_info: FnClGetProgramBuildInfo,
    pub cl_release_program: FnClReleaseProgram,
    pub cl_create_kernel: FnClCreateKernel,
    pub cl_release_kernel: FnClReleaseKernel,
    pub cl_set_kernel_arg: FnClSetKernelArg,
    pub cl_enqueue_nd_range_kernel: FnClEnqueueNDRangeKernel,
    pub cl_finish: FnClFinish,
    /// Kept last so the shared library stays loaded until all symbols are no longer referenced.
    _lib: Library,
}

// SAFETY: OpenClLib holds immutable function pointers into a loaded OpenCL ICD shared library;
// OpenCL runtime entry points are thread-safe to invoke across threads.
unsafe impl Send for OpenClLib {}
// SAFETY: Shared read-only access to immutable function pointers is sound across threads.
unsafe impl Sync for OpenClLib {}

impl OpenClLib {
    /// Dynamically loads the platform OpenCL ICD library and resolves all required symbols.
    pub fn load() -> FireResult<Self> {
        let lib = load_platform_library()?;

        macro_rules! load_req {
            ($name:literal, $ty:ty) => {{
                // SAFETY: Symbol name matches the standard Khronos OpenCL C API signature `$ty`,
                // `_lib` is retained inside `Self` for the full lifetime of the function pointer,
                // and loading as `Option<$ty>` with `lift_option` safely rejects null addresses.
                let sym = unsafe { lib.get::<Option<$ty>>($name) }
                    .map_err(|e| {
                        FireError::BackendUnavailable(format!(
                            "Missing OpenCL symbol {}: {e}",
                            String::from_utf8_lossy($name).trim_end_matches('\0')
                        ))
                    })?
                    .lift_option()
                    .ok_or_else(|| {
                        FireError::BackendUnavailable(format!(
                            "OpenCL symbol {} resolved to null",
                            String::from_utf8_lossy($name).trim_end_matches('\0')
                        ))
                    })?;
                *sym
            }};
        }

        macro_rules! load_opt {
            ($name:literal, $ty:ty) => {{
                // SAFETY: Optional OpenCL 1.2/2.0+ symbol matching Khronos C signature `$ty`.
                // Loading as `Option<$ty>` with `lift_option` safely rejects null addresses.
                unsafe { lib.get::<Option<$ty>>($name) }
                    .ok()
                    .and_then(libloading::Symbol::lift_option)
                    .map(|s| *s)
            }};
        }

        let cl_get_platform_ids = load_req!(b"clGetPlatformIDs\0", FnClGetPlatformIDs);
        let cl_get_device_ids = load_req!(b"clGetDeviceIDs\0", FnClGetDeviceIDs);
        let cl_get_device_info = load_req!(b"clGetDeviceInfo\0", FnClGetDeviceInfo);
        let cl_create_context = load_req!(b"clCreateContext\0", FnClCreateContext);
        let cl_release_context = load_req!(b"clReleaseContext\0", FnClReleaseContext);
        let cl_create_command_queue_with_properties = load_opt!(
            b"clCreateCommandQueueWithProperties\0",
            FnClCreateCommandQueueWithProperties
        );
        let cl_create_command_queue = load_opt!(b"clCreateCommandQueue\0", FnClCreateCommandQueue);
        if cl_create_command_queue_with_properties.is_none() && cl_create_command_queue.is_none() {
            return Err(FireError::BackendUnavailable(
                "OpenCL ICD exposes neither clCreateCommandQueueWithProperties nor clCreateCommandQueue"
                    .into(),
            ));
        }
        let cl_release_command_queue =
            load_req!(b"clReleaseCommandQueue\0", FnClReleaseCommandQueue);
        let cl_create_buffer = load_req!(b"clCreateBuffer\0", FnClCreateBuffer);
        let cl_release_mem_object = load_req!(b"clReleaseMemObject\0", FnClReleaseMemObject);
        let cl_enqueue_read_buffer = load_req!(b"clEnqueueReadBuffer\0", FnClEnqueueReadBuffer);
        let cl_enqueue_write_buffer = load_req!(b"clEnqueueWriteBuffer\0", FnClEnqueueWriteBuffer);
        let cl_enqueue_copy_buffer = load_req!(b"clEnqueueCopyBuffer\0", FnClEnqueueCopyBuffer);
        let cl_enqueue_fill_buffer = load_opt!(b"clEnqueueFillBuffer\0", FnClEnqueueFillBuffer);
        let cl_create_program_with_source =
            load_req!(b"clCreateProgramWithSource\0", FnClCreateProgramWithSource);
        let cl_create_program_with_binary =
            load_req!(b"clCreateProgramWithBinary\0", FnClCreateProgramWithBinary);
        let cl_build_program = load_req!(b"clBuildProgram\0", FnClBuildProgram);
        let cl_get_program_info = load_req!(b"clGetProgramInfo\0", FnClGetProgramInfo);
        let cl_get_program_build_info =
            load_req!(b"clGetProgramBuildInfo\0", FnClGetProgramBuildInfo);
        let cl_release_program = load_req!(b"clReleaseProgram\0", FnClReleaseProgram);
        let cl_create_kernel = load_req!(b"clCreateKernel\0", FnClCreateKernel);
        let cl_release_kernel = load_req!(b"clReleaseKernel\0", FnClReleaseKernel);
        let cl_set_kernel_arg = load_req!(b"clSetKernelArg\0", FnClSetKernelArg);
        let cl_enqueue_nd_range_kernel =
            load_req!(b"clEnqueueNDRangeKernel\0", FnClEnqueueNDRangeKernel);
        let cl_finish = load_req!(b"clFinish\0", FnClFinish);

        Ok(Self {
            cl_get_platform_ids,
            cl_get_device_ids,
            cl_get_device_info,
            cl_create_context,
            cl_release_context,
            cl_create_command_queue_with_properties,
            cl_create_command_queue,
            cl_release_command_queue,
            cl_create_buffer,
            cl_release_mem_object,
            cl_enqueue_read_buffer,
            cl_enqueue_write_buffer,
            cl_enqueue_copy_buffer,
            cl_enqueue_fill_buffer,
            cl_create_program_with_source,
            cl_create_program_with_binary,
            cl_build_program,
            cl_get_program_info,
            cl_get_program_build_info,
            cl_release_program,
            cl_create_kernel,
            cl_release_kernel,
            cl_set_kernel_arg,
            cl_enqueue_nd_range_kernel,
            cl_finish,
            _lib: lib,
        })
    }
}

fn load_platform_library() -> FireResult<Library> {
    #[cfg(target_os = "windows")]
    let candidates: &[&str] = &["OpenCL.dll"];
    #[cfg(target_os = "linux")]
    let candidates: &[&str] = &["libOpenCL.so.1", "libOpenCL.so"];
    #[cfg(target_os = "macos")]
    let candidates: &[&str] = &["/System/Library/Frameworks/OpenCL.framework/OpenCL"];
    #[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
    let candidates: &[&str] = &["libOpenCL.so.1"];

    let mut last_err = String::new();
    for name in candidates {
        // SAFETY: Loading the standard OS OpenCL ICD dynamic library by filename.
        match unsafe { Library::new(name) } {
            Ok(lib) => return Ok(lib),
            Err(e) => last_err = format!("{name}: {e}"),
        }
    }
    Err(FireError::BackendUnavailable(format!(
        "Could not load OpenCL runtime library ({last_err})"
    )))
}

/// Converts a non-zero OpenCL status code into a structured [`FireError::BackendError`].
#[inline]
pub fn cl_check(code: ClInt, op: &str) -> FireResult<()> {
    if code == CL_SUCCESS {
        return Ok(());
    }
    Err(FireError::BackendError(format!(
        "OpenCL {op} failed with code {code} ({})",
        cl_error_name(code)
    )))
}

fn cl_error_name(code: ClInt) -> &'static str {
    match code {
        -1 => "CL_DEVICE_NOT_FOUND",
        -2 => "CL_DEVICE_NOT_AVAILABLE",
        -4 => "CL_MEM_OBJECT_ALLOCATION_FAILURE",
        -5 => "CL_OUT_OF_RESOURCES",
        -6 => "CL_OUT_OF_HOST_MEMORY",
        -8 => "CL_MEM_COPY_OVERLAP",
        -11 => "CL_BUILD_PROGRAM_FAILURE",
        -30 => "CL_INVALID_VALUE",
        -34 => "CL_INVALID_CONTEXT",
        -36 => "CL_INVALID_COMMAND_QUEUE",
        -38 => "CL_INVALID_MEM_OBJECT",
        -42 => "CL_INVALID_BINARY",
        -44 => "CL_INVALID_PROGRAM",
        -45 => "CL_INVALID_PROGRAM_EXECUTABLE",
        -46 => "CL_INVALID_KERNEL_NAME",
        -48 => "CL_INVALID_KERNEL",
        -49 => "CL_INVALID_ARG_INDEX",
        -50 => "CL_INVALID_ARG_VALUE",
        -51 => "CL_INVALID_ARG_SIZE",
        -52 => "CL_INVALID_KERNEL_ARGS",
        -54 => "CL_INVALID_WORK_GROUP_SIZE",
        -55 => "CL_INVALID_WORK_ITEM_SIZE",
        -61 => "CL_INVALID_BUFFER_SIZE",
        _ => "CL_UNKNOWN_ERROR",
    }
}
