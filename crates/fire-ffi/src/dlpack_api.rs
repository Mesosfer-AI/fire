//! True zero-copy CPU DLPack (legacy v0.8 `DLManagedTensor` & v1.0+ `DLManagedTensorVersioned`)
//! and zero-copy external CPU buffer (NumPy) C-ABI interop bindings.
//!
//! All struct layouts match `../pytorch/aten/src/ATen/dlpack.h` byte-for-byte.

use std::ffi::c_void;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use fire_alloc::ExternalCpuBuffer;
use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, FireResult, Shape, Strides};

use crate::handles::{
    catch_handle, catch_i32, catch_ptr, catch_status, decode_dtype, get_tensor, insert_tensor,
    read_slice, validate_out_ptr, write_out_scalar,
};

// ---------------------------------------------------------------------------
// Exact DLPack C-ABI Constants & Structs (matching `aten/src/ATen/dlpack.h`)
// ---------------------------------------------------------------------------

/// Exported DLPack major ABI version (`1.0`).
pub const DLPACK_MAJOR_VERSION: u32 = 1;
/// Exported DLPack minor ABI version (`1.0`).
pub const DLPACK_MINOR_VERSION: u32 = 0;

/// DLPack v1.0+ `flags` bitmask: underlying buffer is read-only.
pub const DLPACK_FLAG_BITMASK_READ_ONLY: u64 = 1 << 0;
/// DLPack v1.0+ `flags` bitmask: exported buffer was copied.
pub const DLPACK_FLAG_BITMASK_IS_COPIED: u64 = 1 << 1;

/// DLPack `DLDeviceType` codes.
pub const K_DL_CPU: i32 = 1;
pub const K_DL_CUDA: i32 = 2;
pub const K_DL_OPENCL: i32 = 4;
pub const K_DL_ROCM: i32 = 10;

/// DLPack `DLDataTypeCode` values.
pub const K_DL_INT: u8 = 0;
pub const K_DL_UINT: u8 = 1;
pub const K_DL_FLOAT: u8 = 2;
pub const K_DL_BFLOAT: u8 = 4;
pub const K_DL_COMPLEX: u8 = 5;
pub const K_DL_BOOL: u8 = 6;
pub const K_DL_FLOAT8_E4M3FN: u8 = 10;
pub const K_DL_FLOAT8_E5M2: u8 = 12;

/// DLPack version header (`struct DLPackVersion`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DLPackVersion {
    pub major: u32,
    pub minor: u32,
}

/// DLPack device descriptor (`struct DLDevice`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DLDevice {
    pub device_type: i32,
    pub device_id: i32,
}

/// DLPack scalar data type descriptor (`struct DLDataType`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DLDataType {
    pub code: u8,
    pub bits: u8,
    pub lanes: u16,
}

/// Non-owning strided tensor descriptor (`struct DLTensor`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DLTensor {
    pub data: *mut c_void,
    pub device: DLDevice,
    pub ndim: i32,
    pub dtype: DLDataType,
    pub shape: *mut i64,
    pub strides: *mut i64,
    pub byte_offset: u64,
}

/// Legacy DLPack v0.8 owning wrapper (`struct DLManagedTensor`).
#[repr(C)]
pub struct DLManagedTensor {
    pub dl_tensor: DLTensor,
    pub manager_ctx: *mut c_void,
    pub deleter: Option<unsafe extern "C" fn(*mut DLManagedTensor)>,
}

/// Versioned DLPack v1.0+ owning wrapper (`struct DLManagedTensorVersioned`).
#[repr(C)]
pub struct DLManagedTensorVersioned {
    pub version: DLPackVersion,
    pub manager_ctx: *mut c_void,
    pub deleter: Option<unsafe extern "C" fn(*mut DLManagedTensorVersioned)>,
    pub flags: u64,
    pub dl_tensor: DLTensor,
}

// ---------------------------------------------------------------------------
// DType Conversion & Export / Import Helpers
// ---------------------------------------------------------------------------

fn dtype_to_dlpack(dtype: DType) -> DLDataType {
    match dtype {
        DType::F32 => DLDataType {
            code: K_DL_FLOAT,
            bits: 32,
            lanes: 1,
        },
        DType::F64 => DLDataType {
            code: K_DL_FLOAT,
            bits: 64,
            lanes: 1,
        },
        DType::F16 => DLDataType {
            code: K_DL_FLOAT,
            bits: 16,
            lanes: 1,
        },
        DType::BF16 => DLDataType {
            code: K_DL_BFLOAT,
            bits: 16,
            lanes: 1,
        },
        DType::I32 => DLDataType {
            code: K_DL_INT,
            bits: 32,
            lanes: 1,
        },
        DType::I64 => DLDataType {
            code: K_DL_INT,
            bits: 64,
            lanes: 1,
        },
        DType::I8 => DLDataType {
            code: K_DL_INT,
            bits: 8,
            lanes: 1,
        },
        DType::U8 => DLDataType {
            code: K_DL_UINT,
            bits: 8,
            lanes: 1,
        },
        DType::Bool => DLDataType {
            code: K_DL_BOOL,
            bits: 8,
            lanes: 1,
        },
        DType::F8E4M3Fn => DLDataType {
            code: K_DL_FLOAT8_E4M3FN,
            bits: 8,
            lanes: 1,
        },
        DType::F8E5M2 => DLDataType {
            code: K_DL_FLOAT8_E5M2,
            bits: 8,
            lanes: 1,
        },
        DType::Complex64 => DLDataType {
            code: K_DL_COMPLEX,
            bits: 64,
            lanes: 1,
        },
        DType::Complex128 => DLDataType {
            code: K_DL_COMPLEX,
            bits: 128,
            lanes: 1,
        },
        DType::I16 => DLDataType {
            code: K_DL_INT,
            bits: 16,
            lanes: 1,
        },
        DType::U16 => DLDataType {
            code: K_DL_UINT,
            bits: 16,
            lanes: 1,
        },
        DType::U32 => DLDataType {
            code: K_DL_UINT,
            bits: 32,
            lanes: 1,
        },
        DType::U64 => DLDataType {
            code: K_DL_UINT,
            bits: 64,
            lanes: 1,
        },
    }
}

fn dtype_from_dlpack(dl: DLDataType) -> FireResult<DType> {
    if dl.lanes != 1 {
        return Err(FireError::DTypeMismatch(format!(
            "DLPack import only supports lanes == 1, got lanes={}",
            dl.lanes
        )));
    }
    match (dl.code, dl.bits) {
        (K_DL_FLOAT, 32) => Ok(DType::F32),
        (K_DL_FLOAT, 64) => Ok(DType::F64),
        (K_DL_FLOAT, 16) => Ok(DType::F16),
        (K_DL_BFLOAT, 16) => Ok(DType::BF16),
        (K_DL_INT, 32) => Ok(DType::I32),
        (K_DL_INT, 64) => Ok(DType::I64),
        (K_DL_INT, 8) => Ok(DType::I8),
        (K_DL_UINT, 8) => Ok(DType::U8),
        (K_DL_BOOL, 8) => Ok(DType::Bool),
        (K_DL_FLOAT8_E4M3FN, 8) => Ok(DType::F8E4M3Fn),
        (K_DL_FLOAT8_E5M2, 8) => Ok(DType::F8E5M2),
        (K_DL_COMPLEX, 64) => Ok(DType::Complex64),
        (K_DL_COMPLEX, 128) => Ok(DType::Complex128),
        (K_DL_INT, 16) => Ok(DType::I16),
        (K_DL_UINT, 16) => Ok(DType::U16),
        (K_DL_UINT, 32) => Ok(DType::U32),
        (K_DL_UINT, 64) => Ok(DType::U64),
        _ => Err(FireError::DTypeMismatch(format!(
            "Unsupported DLPack dtype (code={}, bits={}, lanes={})",
            dl.code, dl.bits, dl.lanes
        ))),
    }
}

/// Heap context keeping the exported Fire `Tensor` (and its `Storage` `Arc`) plus stable
/// `shape`/`strides` buffers alive until the consumer invokes the DLPack deleter.
struct DlPackExportCtx {
    _tensor: Tensor,
    shape: Box<[i64]>,
    strides: Box<[i64]>,
}

fn build_export_dltensor(tensor: Tensor) -> FireResult<(DLTensor, *mut c_void)> {
    if tensor.device() != Device::Cpu {
        return Err(FireError::DeviceMismatch(format!(
            "DLPack CPU export requires a CPU tensor, got {}",
            tensor.device()
        )));
    }

    let ndim = i32::try_from(tensor.rank()).map_err(|_| {
        FireError::InvalidArgument(format!("Tensor rank {} exceeds i32::MAX", tensor.rank()))
    })?;
    let dtype = tensor.dtype();
    let elem_size = dtype.byte_size();

    let (data_ptr, byte_offset): (*mut c_void, u64) = if tensor.numel() == 0 {
        // DLPack spec: zero-size tensors export NULL data pointer and 0 byte offset.
        (ptr::null_mut(), 0)
    } else {
        let base_ptr = tensor.with_view(|view| {
            let bytes = view.buf.cpu_bytes()?;
            Ok(bytes.as_ptr() as *mut c_void)
        })?;
        let off_bytes = tensor
            .storage_offset()
            .checked_mul(elem_size)
            .ok_or_else(|| FireError::OutOfBounds("DLPack byte_offset overflow".into()))?;
        let off_u64 = u64::try_from(off_bytes)
            .map_err(|_| FireError::OutOfBounds("DLPack byte_offset exceeds u64::MAX".into()))?;
        (base_ptr, off_u64)
    };

    let mut shape_vec = Vec::with_capacity(tensor.rank());
    for &d in tensor.dims() {
        let di = i64::try_from(d).map_err(|_| {
            FireError::InvalidArgument(format!("Dimension size {d} exceeds i64::MAX"))
        })?;
        shape_vec.push(di);
    }

    let mut strides_vec = Vec::with_capacity(tensor.rank());
    for &s in tensor.strides().as_slice() {
        let si = i64::try_from(s)
            .map_err(|_| FireError::InvalidArgument(format!("Stride {s} exceeds i64::MAX")))?;
        strides_vec.push(si);
    }

    let mut ctx = Box::new(DlPackExportCtx {
        _tensor: tensor,
        shape: shape_vec.into_boxed_slice(),
        strides: strides_vec.into_boxed_slice(),
    });
    let shape_ptr = if ndim == 0 {
        ptr::null_mut()
    } else {
        ctx.shape.as_mut_ptr()
    };
    let strides_ptr = if ndim == 0 {
        ptr::null_mut()
    } else {
        ctx.strides.as_mut_ptr()
    };
    let manager_ctx = Box::into_raw(ctx).cast::<c_void>();

    let dl_tensor = DLTensor {
        data: data_ptr,
        device: DLDevice {
            device_type: K_DL_CPU,
            device_id: 0,
        },
        ndim,
        dtype: dtype_to_dlpack(dtype),
        shape: shape_ptr,
        strides: strides_ptr,
        byte_offset,
    };
    Ok((dl_tensor, manager_ctx))
}

unsafe extern "C" fn dlpack_legacy_export_deleter(managed: *mut DLManagedTensor) {
    if managed.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: `managed` was allocated via `Box::into_raw` in `fire_tensor_to_dlpack` and the
        // DLPack protocol guarantees `deleter` is invoked at most once.
        let boxed = unsafe { Box::from_raw(managed) };
        if !boxed.manager_ctx.is_null() {
            // SAFETY: `manager_ctx` was allocated via `Box::into_raw(Box<DlPackExportCtx>)`.
            let _ctx = unsafe { Box::from_raw(boxed.manager_ctx.cast::<DlPackExportCtx>()) };
        }
    }));
}

unsafe extern "C" fn dlpack_versioned_export_deleter(managed: *mut DLManagedTensorVersioned) {
    if managed.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: `managed` was allocated via `Box::into_raw` in `fire_tensor_to_dlpack_versioned`
        // and the DLPack protocol guarantees `deleter` is invoked at most once.
        let boxed = unsafe { Box::from_raw(managed) };
        if !boxed.manager_ctx.is_null() {
            // SAFETY: `manager_ctx` was allocated via `Box::into_raw(Box<DlPackExportCtx>)`.
            let _ctx = unsafe { Box::from_raw(boxed.manager_ctx.cast::<DlPackExportCtx>()) };
        }
    }));
}

unsafe extern "C" fn dlpack_legacy_import_deleter(ctx: *mut c_void) {
    if ctx.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let managed = ctx.cast::<DLManagedTensor>();
        // SAFETY: `managed` was passed to `fire_tensor_from_dlpack` as an owning `DLManagedTensor*`
        // and this deleter is invoked exactly once when Fire's `Storage` drops.
        if let Some(deleter) = unsafe { (*managed).deleter } {
            // SAFETY: Producer-provided DLPack deleter expects the original `DLManagedTensor*`.
            unsafe { deleter(managed) };
        }
    }));
}

unsafe extern "C" fn dlpack_versioned_import_deleter(ctx: *mut c_void) {
    if ctx.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let managed = ctx.cast::<DLManagedTensorVersioned>();
        // SAFETY: `managed` was passed to `fire_tensor_from_dlpack` as an owning
        // `DLManagedTensorVersioned*` and this deleter runs once when Fire's `Storage` drops.
        if let Some(deleter) = unsafe { (*managed).deleter } {
            // SAFETY: Producer-provided DLPack deleter expects the original pointer.
            unsafe { deleter(managed) };
        }
    }));
}

/// Armed deleter wrapper guaranteeing caller `deleter(ctx)` is NEVER invoked on error paths
/// prior to `insert_tensor` succeeding (eliminating any double-free with caller teardown).
struct ArmedDeleter {
    ctx: *mut c_void,
    deleter: Option<unsafe extern "C" fn(*mut c_void)>,
    armed: Arc<AtomicBool>,
}

unsafe extern "C" fn armed_external_deleter(raw: *mut c_void) {
    if raw.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: `raw` was allocated via `Box::into_raw(Box<ArmedDeleter>)` in
        // `wrap_armed_deleter` and is reclaimed exactly once when `ExternalCpuBuffer` drops.
        let inner = unsafe { Box::from_raw(raw.cast::<ArmedDeleter>()) };
        if inner.armed.load(Ordering::Acquire) {
            if let Some(deleter) = inner.deleter {
                // SAFETY: Armed only after `insert_tensor` succeeded and Fire took ownership.
                unsafe { deleter(inner.ctx) };
            }
        }
    }));
}

fn wrap_armed_deleter(
    ctx: *mut c_void,
    deleter: Option<unsafe extern "C" fn(*mut c_void)>,
) -> (
    *mut c_void,
    Option<unsafe extern "C" fn(*mut c_void)>,
    Option<Arc<AtomicBool>>,
) {
    match deleter {
        Some(del_fn) => {
            let armed = Arc::new(AtomicBool::new(false));
            let boxed = Box::new(ArmedDeleter {
                ctx,
                deleter: Some(del_fn),
                armed: Arc::clone(&armed),
            });
            (
                Box::into_raw(boxed).cast::<c_void>(),
                Some(armed_external_deleter as unsafe extern "C" fn(*mut c_void)),
                Some(armed),
            )
        }
        None => (ptr::null_mut(), None, None),
    }
}

fn validate_external_bounds(
    shape: &Shape,
    strides: &Strides,
    offset: usize,
    dtype: DType,
    byte_len: usize,
    ptr: *mut u8,
    op: &str,
) -> FireResult<()> {
    if byte_len > isize::MAX as usize {
        return Err(FireError::InvalidArgument(format!(
            "{op}: byte_len {byte_len} exceeds isize::MAX"
        )));
    }
    if byte_len > 0 && ptr.is_null() {
        return Err(FireError::InvalidArgument(format!(
            "{op}: null data pointer with non-zero byte_len {byte_len}"
        )));
    }
    if (ptr as usize).checked_add(byte_len).is_none() {
        return Err(FireError::InvalidArgument(format!(
            "{op}: buffer address range wraps address space (ptr={ptr:p}, byte_len={byte_len})"
        )));
    }
    let elem_size = dtype.byte_size();
    let numel = shape.checked_numel()?;
    if numel > 0 {
        if ptr.is_null() {
            return Err(FireError::InvalidArgument(format!(
                "{op}: null data pointer for non-empty tensor of shape {shape}"
            )));
        }
        let mut max_elem = offset;
        for (&dim, &st) in shape.dims().iter().zip(strides.as_slice()) {
            let span = dim
                .saturating_sub(1)
                .checked_mul(st)
                .ok_or_else(|| FireError::OutOfBounds(format!("{op}: stride span overflow")))?;
            max_elem = max_elem
                .checked_add(span)
                .ok_or_else(|| FireError::OutOfBounds(format!("{op}: element offset overflow")))?;
        }
        let min_elems = max_elem
            .checked_add(1)
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: element count overflow")))?;
        let required_bytes = min_elems
            .checked_mul(elem_size)
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: byte size overflow")))?;
        if required_bytes > byte_len {
            return Err(FireError::OutOfBounds(format!(
                "{op}: view requires {required_bytes} bytes, but buffer has {byte_len} bytes"
            )));
        }
    } else {
        let offset_bytes = offset
            .checked_mul(elem_size)
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: offset byte overflow")))?;
        if offset_bytes > byte_len {
            return Err(FireError::OutOfBounds(format!(
                "{op}: storage offset {offset} ({offset_bytes} bytes) exceeds buffer length {byte_len}"
            )));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Exported C-ABI Entrypoints
// ---------------------------------------------------------------------------

/// Returns `1` if `handle` is backed by a read-only external buffer, `0` if writable,
/// or `-1` on error (setting `fire_last_error`).
#[no_mangle]
pub extern "C" fn fire_tensor_is_read_only(handle: u64) -> i32 {
    catch_i32(|| Ok(i32::from(get_tensor(handle)?.is_read_only())))
}

/// Exports a CPU tensor as a heap-allocated legacy v0.8 `DLManagedTensor*` with ZERO copy.
///
/// The exported `DLManagedTensor` keeps a cloned `Tensor` (preserving its `Storage` allocation)
/// alive until the consumer invokes `managed->deleter(managed)`. Returns `NULL` and sets
/// `fire_last_error` on failure (e.g. non-CPU tensor, read-only tensor, or invalid handle).
#[no_mangle]
pub extern "C" fn fire_tensor_to_dlpack(handle: u64) -> *mut c_void {
    catch_ptr(|| {
        let tensor = get_tensor(handle)?;
        if tensor.is_read_only() {
            return Err(FireError::InvalidArgument(
                "Cannot export a read-only tensor via legacy DLPack v0.8; use versioned DLPack v1.0+ (__dlpack__)"
                    .into(),
            ));
        }
        let (dl_tensor, manager_ctx) = build_export_dltensor(tensor)?;
        let managed = Box::new(DLManagedTensor {
            dl_tensor,
            manager_ctx,
            deleter: Some(dlpack_legacy_export_deleter),
        });
        Ok(Box::into_raw(managed).cast::<c_void>())
    })
}

/// Exports a CPU tensor as a heap-allocated v1.0 `DLManagedTensorVersioned*` with ZERO copy,
/// propagating `DLPACK_FLAG_BITMASK_READ_ONLY` when the tensor is backed by read-only storage.
///
/// The exported struct keeps the underlying CPU `Storage` alive until the consumer invokes
/// `managed->deleter(managed)`. Returns `NULL` and sets `fire_last_error` on failure.
#[no_mangle]
pub extern "C" fn fire_tensor_to_dlpack_versioned(handle: u64) -> *mut c_void {
    catch_ptr(|| {
        let tensor = get_tensor(handle)?;
        let flags = if tensor.is_read_only() {
            DLPACK_FLAG_BITMASK_READ_ONLY
        } else {
            0
        };
        let (dl_tensor, manager_ctx) = build_export_dltensor(tensor)?;
        let managed = Box::new(DLManagedTensorVersioned {
            version: DLPackVersion {
                major: DLPACK_MAJOR_VERSION,
                minor: DLPACK_MINOR_VERSION,
            },
            manager_ctx,
            deleter: Some(dlpack_versioned_export_deleter),
            flags,
            dl_tensor,
        });
        Ok(Box::into_raw(managed).cast::<c_void>())
    })
}

/// Imports a CPU `DLManagedTensor*` (`is_versioned == 0`) or `DLManagedTensorVersioned*`
/// (`is_versioned != 0`) into Fire with ZERO copy, returning a new tensor handle (`0` on error).
///
/// Ownership contract:
/// - On success (non-zero handle), Fire takes ownership of `managed_ptr` and invokes
///   `managed->deleter(managed)` exactly once when the resulting `Storage` drops.
/// - On error (`0`), validation fails *before* taking ownership so the caller (e.g. Python
///   `PyCapsule` destructor) remains responsible for invoking `deleter` without double-free.
///
/// # Safety
/// `managed_ptr` must be a valid pointer to a live `DLManagedTensor` (when `is_versioned == 0`)
/// or `DLManagedTensorVersioned` (when `is_versioned != 0`), with valid `shape`, `strides` (if
/// non-null), and `data` memory until its `deleter` is invoked.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_from_dlpack(
    managed_ptr: *mut c_void,
    is_versioned: i32,
) -> u64 {
    catch_handle(|| {
        if managed_ptr.is_null() {
            return Err(FireError::InvalidArgument(
                "fire_tensor_from_dlpack: null managed_ptr".into(),
            ));
        }

        let (dl_tensor, import_deleter, read_only): (
            DLTensor,
            Option<unsafe extern "C" fn(*mut c_void)>,
            bool,
        ) = if is_versioned != 0 {
            let align = std::mem::align_of::<DLManagedTensorVersioned>();
            if !(managed_ptr as usize).is_multiple_of(align) {
                return Err(FireError::InvalidArgument(format!(
                    "fire_tensor_from_dlpack: unaligned DLManagedTensorVersioned pointer {managed_ptr:p}"
                )));
            }
            // SAFETY: Caller guarantees `managed_ptr` points to a valid aligned `DLManagedTensorVersioned`.
            let managed = unsafe { &*managed_ptr.cast::<DLManagedTensorVersioned>() };
            if managed.version.major != DLPACK_MAJOR_VERSION {
                return Err(FireError::InvalidArgument(format!(
                    "Unsupported DLPack major version {} (expected {DLPACK_MAJOR_VERSION})",
                    managed.version.major
                )));
            }
            let del = managed
                .deleter
                .map(|_| dlpack_versioned_import_deleter as unsafe extern "C" fn(*mut c_void));
            let ro = (managed.flags & DLPACK_FLAG_BITMASK_READ_ONLY) != 0;
            (managed.dl_tensor, del, ro)
        } else {
            let align = std::mem::align_of::<DLManagedTensor>();
            if !(managed_ptr as usize).is_multiple_of(align) {
                return Err(FireError::InvalidArgument(format!(
                    "fire_tensor_from_dlpack: unaligned DLManagedTensor pointer {managed_ptr:p}"
                )));
            }
            // SAFETY: Caller guarantees `managed_ptr` points to a valid aligned `DLManagedTensor`.
            let managed = unsafe { &*managed_ptr.cast::<DLManagedTensor>() };
            let del = managed
                .deleter
                .map(|_| dlpack_legacy_import_deleter as unsafe extern "C" fn(*mut c_void));
            (managed.dl_tensor, del, false)
        };

        if dl_tensor.device.device_type != K_DL_CPU {
            return Err(FireError::DeviceMismatch(format!(
                "fire_tensor_from_dlpack only supports kDLCPU (1), got device_type={}",
                dl_tensor.device.device_type
            )));
        }
        if dl_tensor.ndim < 0 {
            return Err(FireError::InvalidArgument(format!(
                "fire_tensor_from_dlpack: negative ndim {}",
                dl_tensor.ndim
            )));
        }
        let ndim = dl_tensor.ndim as usize;
        let dtype = dtype_from_dlpack(dl_tensor.dtype)?;
        let elem_size = dtype.byte_size();

        if !dl_tensor.byte_offset.is_multiple_of(elem_size as u64) {
            return Err(FireError::InvalidArgument(format!(
                "fire_tensor_from_dlpack: byte_offset {} is not a multiple of element size {elem_size}",
                dl_tensor.byte_offset
            )));
        }
        let byte_offset = usize::try_from(dl_tensor.byte_offset)
            .map_err(|_| FireError::OutOfBounds("DLPack byte_offset overflows usize".into()))?;
        if byte_offset > isize::MAX as usize {
            return Err(FireError::OutOfBounds(format!(
                "fire_tensor_from_dlpack: byte_offset {byte_offset} exceeds isize::MAX"
            )));
        }

        let mut dims = Vec::with_capacity(ndim);
        if ndim > 0 {
            // SAFETY: `ndim > 0`; `read_slice` validates `dl_tensor.shape` is non-null and aligned.
            let raw_shape = unsafe { read_slice(dl_tensor.shape, ndim, "dl_tensor.shape")? };
            for &d in raw_shape {
                if d < 0 {
                    return Err(FireError::InvalidArgument(format!(
                        "fire_tensor_from_dlpack: negative dimension {d}"
                    )));
                }
                dims.push(usize::try_from(d).map_err(|_| {
                    FireError::InvalidArgument(format!("DLPack dimension {d} overflows usize"))
                })?);
            }
        }
        let shape_obj = Shape::try_new(&dims)?;

        let strides_obj = if ndim == 0 || dl_tensor.strides.is_null() {
            Strides::contiguous(&shape_obj)
        } else {
            // SAFETY: `ndim > 0` and `dl_tensor.strides` was verified non-null.
            let raw_strides = unsafe { read_slice(dl_tensor.strides, ndim, "dl_tensor.strides")? };
            let mut stride_vals = Vec::with_capacity(ndim);
            for &s in raw_strides {
                if s < 0 {
                    return Err(FireError::InvalidArgument(format!(
                        "fire_tensor_from_dlpack: negative stride {s} is not supported for zero-copy import"
                    )));
                }
                stride_vals.push(usize::try_from(s).map_err(|_| {
                    FireError::InvalidArgument(format!("DLPack stride {s} overflows usize"))
                })?);
            }
            Strides::new(&stride_vals)
        };

        // Shift base pointer by `byte_offset` with `offset_elems = 0` so disjoint slices of a
        // shared allocation occupy strictly non-overlapping `ExternalCpuBuffer` byte ranges.
        let numel = shape_obj.checked_numel()?;
        let (shifted_ptr, byte_len): (*mut u8, usize) = if numel == 0 {
            // Zero-element tensors never dereference `data`; avoid pointer arithmetic on an
            // arbitrary `byte_offset` that may not point within an active allocation.
            (ptr::null_mut(), 0)
        } else {
            if dl_tensor.data.is_null() {
                return Err(FireError::InvalidArgument(
                    "fire_tensor_from_dlpack: null data pointer for non-empty tensor".into(),
                ));
            }
            let mut max_elem = 0usize;
            for (&dim, &st) in shape_obj.dims().iter().zip(strides_obj.as_slice()) {
                let span = dim
                    .saturating_sub(1)
                    .checked_mul(st)
                    .ok_or_else(|| FireError::OutOfBounds("DLPack stride span overflow".into()))?;
                max_elem = max_elem.checked_add(span).ok_or_else(|| {
                    FireError::OutOfBounds("DLPack element offset overflow".into())
                })?;
            }
            let required_elems = max_elem
                .checked_add(1)
                .ok_or_else(|| FireError::OutOfBounds("DLPack element span overflow".into()))?;
            let span_bytes = required_elems
                .checked_mul(elem_size)
                .ok_or_else(|| FireError::OutOfBounds("DLPack byte span overflow".into()))?;
            let total_bytes = byte_offset
                .checked_add(span_bytes)
                .filter(|&end| end <= isize::MAX as usize)
                .ok_or_else(|| {
                    FireError::OutOfBounds("DLPack total byte span exceeds isize::MAX".into())
                })?;
            if (dl_tensor.data as usize).checked_add(total_bytes).is_none() {
                return Err(FireError::OutOfBounds(
                    "fire_tensor_from_dlpack: data pointer + byte_offset + span wraps address space"
                        .into(),
                ));
            }
            let ptr_u8 = if byte_offset == 0 {
                dl_tensor.data.cast::<u8>()
            } else {
                // SAFETY: `dl_tensor.data` is non-null, `byte_offset + span_bytes <= isize::MAX`,
                // and `(dl_tensor.data as usize) + byte_offset + span_bytes` does not wrap.
                unsafe { dl_tensor.data.cast::<u8>().add(byte_offset) }
            };
            (ptr_u8, span_bytes)
        };

        validate_external_bounds(
            &shape_obj,
            &strides_obj,
            0,
            dtype,
            byte_len,
            shifted_ptr,
            "fire_tensor_from_dlpack",
        )?;

        let (ext_ctx, ext_del, armed_opt) = wrap_armed_deleter(managed_ptr, import_deleter);
        // SAFETY: All bounds and non-null checks succeeded above; `shifted_ptr` remains valid for
        // `byte_len` bytes until `import_deleter(managed_ptr)` runs on drop (only after arming).
        let ext = unsafe { ExternalCpuBuffer::from_raw(shifted_ptr, byte_len, ext_ctx, ext_del) };
        let tensor = Tensor::from_external_cpu_with_readonly(
            ext,
            shape_obj,
            strides_obj,
            0,
            dtype,
            read_only,
        )?;
        let h = insert_tensor(tensor)?;
        if let Some(flag) = armed_opt {
            flag.store(true, Ordering::Release);
        }
        Ok(h)
    })
}

/// Writes the raw element-0 memory address (`base_ptr + storage_offset * elem_size`) of `handle`
/// into `*out_ptr`, returning `0` on success or `-1` on error (e.g. OpenCL iGPU buffer handles).
///
/// Supports CPU, CUDA, ROCm, and Meta tensors (`0` for `Device::Meta` and empty storages).
///
/// # Safety
/// `out_ptr` must be a valid non-null, aligned, writable pointer to a `usize` (may be uninitialized).
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_data_ptr(handle: u64, out_ptr: *mut usize) -> i32 {
    catch_status(|| {
        validate_out_ptr(out_ptr, 1, "out_ptr")?;
        let addr = get_tensor(handle)?.raw_data_ptr()?;
        // SAFETY: `out_ptr` was validated non-null, aligned, and non-wrapping; caller guarantees writability for one `usize`.
        unsafe { write_out_scalar(out_ptr, addr) };
        Ok(())
    })
}

/// Creates a zero-copy CPU `Tensor` backed directly by an external byte buffer with explicit
/// `read_only` protection (`read_only != 0` rejects any in-place write with `INVALID_ARGUMENT`).
///
/// Ownership contract:
/// - On success (non-zero handle), `deleter(ctx)` is invoked once when the `Storage` drops.
/// - On ANY error (`0`), `ArmedDeleter` stays disarmed so `deleter(ctx)` is NEVER invoked by
///   Rust, eliminating double-free while the caller releases `ctx`.
///
/// # Safety
/// - When `byte_len > 0`, `ptr` must be non-null and valid for reads (and writes when
///   `read_only == 0`) of `byte_len` bytes until `deleter(ctx)` is invoked.
/// - `shape_ptr` must be valid for reads of `ndim` elements when `ndim > 0`.
/// - `strides_ptr` must be `NULL` or valid for reads of `ndim` elements when `ndim > 0`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_tensor_from_external_cpu_ro(
    ptr: *mut u8,
    byte_len: usize,
    shape_ptr: *const usize,
    strides_ptr: *const isize,
    ndim: usize,
    dtype_code: i32,
    read_only: i32,
    ctx: *mut c_void,
    deleter: Option<unsafe extern "C" fn(*mut c_void)>,
) -> u64 {
    catch_handle(|| {
        let dtype = decode_dtype(dtype_code)?;
        // SAFETY: Caller guarantees `shape_ptr` is readable for `ndim` elements when `ndim > 0`.
        let shape_slice = unsafe { read_slice(shape_ptr, ndim, "shape_ptr")? };
        let shape_obj = Shape::try_new(shape_slice)?;

        let strides_obj = if ndim == 0 || strides_ptr.is_null() {
            Strides::contiguous(&shape_obj)
        } else {
            // SAFETY: `ndim > 0` and `strides_ptr` was checked non-null.
            let raw_strides = unsafe { read_slice(strides_ptr, ndim, "strides_ptr")? };
            let mut stride_vals = Vec::with_capacity(ndim);
            for &s in raw_strides {
                if s < 0 {
                    return Err(FireError::InvalidArgument(format!(
                        "fire_tensor_from_external_cpu_ro: negative stride {s} is not supported for zero-copy import"
                    )));
                }
                stride_vals.push(s as usize);
            }
            Strides::new(&stride_vals)
        };

        validate_external_bounds(
            &shape_obj,
            &strides_obj,
            0,
            dtype,
            byte_len,
            ptr,
            "fire_tensor_from_external_cpu_ro",
        )?;

        let (ext_ctx, ext_del, armed_opt) = wrap_armed_deleter(ctx, deleter);
        // SAFETY: Validation above guarantees `ptr` is valid for `byte_len` bytes (or `byte_len == 0`)
        // and all indexed elements fall within `0..byte_len` until `deleter(ctx)` runs.
        let ext = unsafe { ExternalCpuBuffer::from_raw(ptr, byte_len, ext_ctx, ext_del) };
        let tensor = Tensor::from_external_cpu_with_readonly(
            ext,
            shape_obj,
            strides_obj,
            0,
            dtype,
            read_only != 0,
        )?;
        let h = insert_tensor(tensor)?;
        if let Some(flag) = armed_opt {
            flag.store(true, Ordering::Release);
        }
        Ok(h)
    })
}

/// Creates a writable zero-copy CPU `Tensor` backed directly by an external byte buffer
/// (delegates to [`fire_tensor_from_external_cpu_ro`] with `read_only = 0`).
///
/// # Safety
/// See [`fire_tensor_from_external_cpu_ro`].
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_tensor_from_external_cpu(
    ptr: *mut u8,
    byte_len: usize,
    shape_ptr: *const usize,
    strides_ptr: *const isize,
    ndim: usize,
    dtype_code: i32,
    ctx: *mut c_void,
    deleter: Option<unsafe extern "C" fn(*mut c_void)>,
) -> u64 {
    // SAFETY: Identical caller safety preconditions with `read_only = 0`.
    unsafe {
        fire_tensor_from_external_cpu_ro(
            ptr,
            byte_len,
            shape_ptr,
            strides_ptr,
            ndim,
            dtype_code,
            0,
            ctx,
            deleter,
        )
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;
    use crate::handles::remove_tensor;

    unsafe extern "C" fn count_deleter(ctx: *mut c_void) {
        if !ctx.is_null() {
            // SAFETY: Test passes a valid `&AtomicUsize` pointer alive for the entire test.
            let counter = unsafe { &*(ctx as *const AtomicUsize) };
            counter.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[test]
    fn test_dlpack_and_external_cpu_complex64_and_complex128() {
        // Complex64 (8-byte elem, dtype code 11) zero-copy external + DLPack roundtrip
        let mut c64_data: Vec<f32> = vec![1.0, 2.0, -3.5, 4.25, 0.5, -1.5];
        let c64_shape = [3usize];
        let c64_counter = AtomicUsize::new(0);
        // SAFETY: `c64_data` and `c64_shape` outlive both handles; `c64_counter` stays alive.
        let h64 = unsafe {
            fire_tensor_from_external_cpu(
                c64_data.as_mut_ptr().cast::<u8>(),
                c64_data.len() * 4,
                c64_shape.as_ptr(),
                ptr::null(),
                1,
                11,
                (&c64_counter as *const AtomicUsize as *mut AtomicUsize).cast::<c_void>(),
                Some(count_deleter),
            )
        };
        assert_ne!(h64, 0);
        let t64 = get_tensor(h64).unwrap();
        assert_eq!(t64.dtype(), DType::Complex64);
        assert_eq!(
            t64.to_c64_vec().unwrap(),
            vec![(1.0, 2.0), (-3.5, 4.25), (0.5, -1.5)]
        );

        let dl_v1 = fire_tensor_to_dlpack_versioned(h64);
        assert!(!dl_v1.is_null());
        // SAFETY: `dl_v1` is a valid non-null `DLManagedTensorVersioned*` returned above.
        let managed = unsafe { &*dl_v1.cast::<DLManagedTensorVersioned>() };
        assert_eq!(managed.dl_tensor.dtype.code, K_DL_COMPLEX);
        assert_eq!(managed.dl_tensor.dtype.bits, 64);
        assert_eq!(managed.dl_tensor.dtype.lanes, 1);

        // SAFETY: `dl_v1` is a valid owning versioned DLPack pointer transferred to Fire.
        let h64_imp = unsafe { fire_tensor_from_dlpack(dl_v1, 1) };
        assert_ne!(h64_imp, 0);
        let mut addr_orig = 0usize;
        let mut addr_imp = 0usize;
        // SAFETY: `&mut addr_orig` is a valid writable `usize` slot.
        assert_eq!(unsafe { fire_tensor_data_ptr(h64, &mut addr_orig) }, 0);
        // SAFETY: `&mut addr_imp` is a valid writable `usize` slot.
        assert_eq!(unsafe { fire_tensor_data_ptr(h64_imp, &mut addr_imp) }, 0);
        assert_eq!(addr_orig, addr_imp);
        assert_eq!(
            get_tensor(h64_imp).unwrap().to_c64_vec().unwrap(),
            vec![(1.0, 2.0), (-3.5, 4.25), (0.5, -1.5)]
        );
        drop(t64);
        remove_tensor(h64).unwrap();
        assert_eq!(c64_counter.load(Ordering::SeqCst), 0);
        remove_tensor(h64_imp).unwrap();
        assert_eq!(c64_counter.load(Ordering::SeqCst), 1);

        // Complex128 (16-byte elem, dtype code 12) read-only external + versioned DLPack roundtrip
        let mut c128_data: Vec<f64> = vec![10.25, -2.5, 3.75, 8.125];
        let c128_shape = [2usize];
        // SAFETY: `c128_data` and `c128_shape` outlive both handles.
        let h128 = unsafe {
            fire_tensor_from_external_cpu_ro(
                c128_data.as_mut_ptr().cast::<u8>(),
                c128_data.len() * 8,
                c128_shape.as_ptr(),
                ptr::null(),
                1,
                12,
                1,
                ptr::null_mut(),
                None,
            )
        };
        assert_ne!(h128, 0);
        assert_eq!(fire_tensor_is_read_only(h128), 1);
        assert_eq!(
            get_tensor(h128).unwrap().to_c128_vec().unwrap(),
            vec![(10.25, -2.5), (3.75, 8.125)]
        );

        // Legacy v0.8 rejects read-only, versioned v1.0 preserves READ_ONLY flag
        assert!(fire_tensor_to_dlpack(h128).is_null());
        let dl128 = fire_tensor_to_dlpack_versioned(h128);
        assert!(!dl128.is_null());
        // SAFETY: `dl128` is a valid non-null `DLManagedTensorVersioned*` returned above.
        let m128 = unsafe { &*dl128.cast::<DLManagedTensorVersioned>() };
        assert_eq!(m128.dl_tensor.dtype.code, K_DL_COMPLEX);
        assert_eq!(m128.dl_tensor.dtype.bits, 128);
        assert_eq!(m128.dl_tensor.dtype.lanes, 1);
        assert_ne!(m128.flags & DLPACK_FLAG_BITMASK_READ_ONLY, 0);

        // SAFETY: `dl128` is a valid owning versioned DLPack pointer transferred to Fire.
        let h128_imp = unsafe { fire_tensor_from_dlpack(dl128, 1) };
        assert_ne!(h128_imp, 0);
        assert_eq!(fire_tensor_is_read_only(h128_imp), 1);
        assert_eq!(
            get_tensor(h128_imp).unwrap().to_c128_vec().unwrap(),
            vec![(10.25, -2.5), (3.75, 8.125)]
        );
        remove_tensor(h128).unwrap();
        remove_tensor(h128_imp).unwrap();
    }

    #[test]
    fn test_dlpack_roundtrip_i16_u16_u32_u64() {
        // I16 (code 0, bits 16)
        let t_i16 = Tensor::from_i16(&[i16::MIN, -42, 0, i16::MAX], &[2, 2], Device::Cpu).unwrap();
        let h_i16 = insert_tensor(t_i16).unwrap();
        let dl_i16 = fire_tensor_to_dlpack(h_i16);
        assert!(!dl_i16.is_null());
        // SAFETY: `dl_i16` is a valid `DLManagedTensor*` returned above.
        let m_i16 = unsafe { &*dl_i16.cast::<DLManagedTensor>() };
        assert_eq!(
            m_i16.dl_tensor.dtype,
            DLDataType {
                code: K_DL_INT,
                bits: 16,
                lanes: 1
            }
        );
        // SAFETY: `dl_i16` ownership transfers into Fire.
        let h_i16_imp = unsafe { fire_tensor_from_dlpack(dl_i16, 0) };
        assert_ne!(h_i16_imp, 0);
        assert_eq!(
            get_tensor(h_i16_imp).unwrap().to_i16_vec().unwrap(),
            vec![i16::MIN, -42, 0, i16::MAX]
        );
        remove_tensor(h_i16).unwrap();
        remove_tensor(h_i16_imp).unwrap();

        // U16 (code 1, bits 16)
        let t_u16 = Tensor::from_u16(&[0, 123, 65535], &[3], Device::Cpu).unwrap();
        let h_u16 = insert_tensor(t_u16).unwrap();
        let dl_u16 = fire_tensor_to_dlpack_versioned(h_u16);
        assert!(!dl_u16.is_null());
        // SAFETY: `dl_u16` is a valid `DLManagedTensorVersioned*` returned above.
        let m_u16 = unsafe { &*dl_u16.cast::<DLManagedTensorVersioned>() };
        assert_eq!(
            m_u16.dl_tensor.dtype,
            DLDataType {
                code: K_DL_UINT,
                bits: 16,
                lanes: 1
            }
        );
        // SAFETY: `dl_u16` ownership transfers into Fire.
        let h_u16_imp = unsafe { fire_tensor_from_dlpack(dl_u16, 1) };
        assert_ne!(h_u16_imp, 0);
        assert_eq!(
            get_tensor(h_u16_imp).unwrap().to_u16_vec().unwrap(),
            vec![0, 123, 65535]
        );
        remove_tensor(h_u16).unwrap();
        remove_tensor(h_u16_imp).unwrap();

        // U32 (code 1, bits 32)
        let t_u32 = Tensor::from_u32(&[0, 1_000_000, u32::MAX], &[3], Device::Cpu).unwrap();
        let h_u32 = insert_tensor(t_u32).unwrap();
        let dl_u32 = fire_tensor_to_dlpack_versioned(h_u32);
        assert!(!dl_u32.is_null());
        // SAFETY: `dl_u32` is a valid `DLManagedTensorVersioned*` returned above.
        let m_u32 = unsafe { &*dl_u32.cast::<DLManagedTensorVersioned>() };
        assert_eq!(
            m_u32.dl_tensor.dtype,
            DLDataType {
                code: K_DL_UINT,
                bits: 32,
                lanes: 1
            }
        );
        // SAFETY: `dl_u32` ownership transfers into Fire.
        let h_u32_imp = unsafe { fire_tensor_from_dlpack(dl_u32, 1) };
        assert_ne!(h_u32_imp, 0);
        assert_eq!(
            get_tensor(h_u32_imp).unwrap().to_u32_vec().unwrap(),
            vec![0, 1_000_000, u32::MAX]
        );
        remove_tensor(h_u32).unwrap();
        remove_tensor(h_u32_imp).unwrap();

        // U64 (code 1, bits 64)
        let t_u64 = Tensor::from_u64(&[0, 1u64 << 62, u64::MAX], &[3], Device::Cpu).unwrap();
        let h_u64 = insert_tensor(t_u64).unwrap();
        let dl_u64 = fire_tensor_to_dlpack_versioned(h_u64);
        assert!(!dl_u64.is_null());
        // SAFETY: `dl_u64` is a valid `DLManagedTensorVersioned*` returned above.
        let m_u64 = unsafe { &*dl_u64.cast::<DLManagedTensorVersioned>() };
        assert_eq!(
            m_u64.dl_tensor.dtype,
            DLDataType {
                code: K_DL_UINT,
                bits: 64,
                lanes: 1
            }
        );
        // SAFETY: `dl_u64` ownership transfers into Fire.
        let h_u64_imp = unsafe { fire_tensor_from_dlpack(dl_u64, 1) };
        assert_ne!(h_u64_imp, 0);
        assert_eq!(
            get_tensor(h_u64_imp).unwrap().to_u64_vec().unwrap(),
            vec![0, 1u64 << 62, u64::MAX]
        );
        remove_tensor(h_u64).unwrap();
        remove_tensor(h_u64_imp).unwrap();
    }

    #[test]
    fn test_data_ptr_uninit_empty_dlpack_wraparound_and_reentrant_drop() {
        use std::mem::MaybeUninit;
        use std::sync::atomic::AtomicU64;

        // 1. `fire_tensor_data_ptr` writes into uninitialized `MaybeUninit<usize>` without UB.
        let t = Tensor::from_f32(&[1.0, 2.0], &[2], Device::Cpu).unwrap();
        let ht = insert_tensor(t).unwrap();
        let mut uninit_addr = MaybeUninit::<usize>::uninit();
        // SAFETY: `uninit_addr` is aligned and writable for one `usize`.
        assert_eq!(
            unsafe { fire_tensor_data_ptr(ht, uninit_addr.as_mut_ptr()) },
            0
        );
        // SAFETY: `fire_tensor_data_ptr` returned 0 after initializing `uninit_addr`.
        assert_ne!(unsafe { uninit_addr.assume_init() }, 0);
        // SAFETY: Null pointer is rejected cleanly before writing.
        assert_eq!(unsafe { fire_tensor_data_ptr(ht, ptr::null_mut()) }, -1);
        remove_tensor(ht).unwrap();

        // 2. Zero-element DLPack import ignores `byte_offset` without pointer arithmetic and still
        //    invokes deleter once on drop.
        let empty_deleter_hits = AtomicUsize::new(0);
        unsafe extern "C" fn empty_dl_deleter(managed: *mut DLManagedTensor) {
            if !managed.is_null() {
                // SAFETY: `managed` was allocated via `Box::into_raw` below and deleted once.
                let boxed = unsafe { Box::from_raw(managed) };
                if !boxed.manager_ctx.is_null() {
                    // SAFETY: `manager_ctx` points to `empty_deleter_hits` alive for the test.
                    let counter = unsafe { &*(boxed.manager_ctx as *const AtomicUsize) };
                    counter.fetch_add(1, Ordering::SeqCst);
                }
            }
        }
        let mut empty_shape = [0i64, 4i64];
        let managed_empty = Box::into_raw(Box::new(DLManagedTensor {
            dl_tensor: DLTensor {
                data: (usize::MAX - 3) as *mut c_void,
                device: DLDevice {
                    device_type: K_DL_CPU,
                    device_id: 0,
                },
                ndim: 2,
                dtype: dtype_to_dlpack(DType::F32),
                shape: empty_shape.as_mut_ptr(),
                strides: ptr::null_mut(),
                byte_offset: 64,
            },
            manager_ctx: (&empty_deleter_hits as *const AtomicUsize as *mut AtomicUsize)
                .cast::<c_void>(),
            deleter: Some(empty_dl_deleter),
        }));
        // SAFETY: `managed_empty` is a valid aligned `DLManagedTensor*` with valid shape array.
        let h_empty = unsafe { fire_tensor_from_dlpack(managed_empty.cast::<c_void>(), 0) };
        assert_ne!(h_empty, 0);
        assert_eq!(get_tensor(h_empty).unwrap().numel(), 0);
        assert_eq!(empty_deleter_hits.load(Ordering::SeqCst), 0);
        remove_tensor(h_empty).unwrap();
        assert_eq!(empty_deleter_hits.load(Ordering::SeqCst), 1);

        // 3. Non-empty DLPack & external CPU buffers reject address wrap-around without calling deleter.
        let mut wrap_shape_dl = [2i64];
        let wrap_hits = AtomicUsize::new(0);
        let mut managed_wrap = DLManagedTensor {
            dl_tensor: DLTensor {
                data: (usize::MAX - 3) as *mut c_void,
                device: DLDevice {
                    device_type: K_DL_CPU,
                    device_id: 0,
                },
                ndim: 1,
                dtype: dtype_to_dlpack(DType::F32),
                shape: wrap_shape_dl.as_mut_ptr(),
                strides: ptr::null_mut(),
                byte_offset: 0,
            },
            manager_ctx: (&wrap_hits as *const AtomicUsize as *mut AtomicUsize).cast::<c_void>(),
            deleter: Some(empty_dl_deleter),
        };
        // SAFETY: `managed_wrap` is a valid aligned `DLManagedTensor` whose data pointer wraps.
        let h_wrap_dl = unsafe {
            fire_tensor_from_dlpack((&mut managed_wrap as *mut DLManagedTensor).cast(), 0)
        };
        assert_eq!(h_wrap_dl, 0);
        assert_eq!(wrap_hits.load(Ordering::SeqCst), 0);

        let wrap_shape_ext = [2usize];
        // SAFETY: Wrap-around pointer is rejected before `ExternalCpuBuffer::from_raw` or dereference.
        let h_wrap_ext = unsafe {
            fire_tensor_from_external_cpu_ro(
                (usize::MAX - 3) as *mut u8,
                8,
                wrap_shape_ext.as_ptr(),
                ptr::null(),
                1,
                0,
                0,
                (&wrap_hits as *const AtomicUsize as *mut AtomicUsize).cast::<c_void>(),
                Some(count_deleter),
            )
        };
        assert_eq!(h_wrap_ext, 0);
        assert_eq!(wrap_hits.load(Ordering::SeqCst), 0);

        // 4. Re-entrant `remove_tensor` inside an external buffer deleter must not self-deadlock.
        let companion =
            insert_tensor(Tensor::from_f32(&[9.0], &[1], Device::Cpu).unwrap()).unwrap();
        let companion_slot = AtomicU64::new(companion);
        unsafe extern "C" fn reentrant_deleter(ctx: *mut c_void) {
            if !ctx.is_null() {
                // SAFETY: `ctx` points to `companion_slot` alive for the test.
                let slot = unsafe { &*(ctx as *const AtomicU64) };
                let other = slot.swap(0, Ordering::AcqRel);
                if other != 0 {
                    let _ = remove_tensor(other);
                }
            }
        }
        let mut backing = vec![42.0f32; 2];
        let ext_shape = [2usize];
        // SAFETY: `backing`, `ext_shape`, and `companion_slot` outlive `h_reent`.
        let h_reent = unsafe {
            fire_tensor_from_external_cpu(
                backing.as_mut_ptr().cast::<u8>(),
                backing.len() * 4,
                ext_shape.as_ptr(),
                ptr::null(),
                1,
                0,
                (&companion_slot as *const AtomicU64 as *mut AtomicU64).cast::<c_void>(),
                Some(reentrant_deleter),
            )
        };
        assert_ne!(h_reent, 0);
        remove_tensor(h_reent).unwrap();
        assert_eq!(companion_slot.load(Ordering::Acquire), 0);
        assert!(get_tensor(companion).is_err());
    }

    #[test]
    fn test_fire_tensor_data_ptr_meta_sliced_view_and_null_out_ptr() {
        let meta = Tensor::empty(&[2, 3], DType::F32, Device::Meta).unwrap();
        let h_meta = insert_tensor(meta).unwrap();
        let mut meta_addr = usize::MAX;
        // SAFETY: `&mut meta_addr` is aligned and writable for one `usize`.
        assert_eq!(unsafe { fire_tensor_data_ptr(h_meta, &mut meta_addr) }, 0);
        assert_eq!(meta_addr, 0);
        remove_tensor(h_meta).unwrap();

        let base = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], Device::Cpu).unwrap();
        let view = base.narrow(0, 1, 1).unwrap();
        assert_eq!(view.storage_offset(), 3);
        let h_base = insert_tensor(base).unwrap();
        let h_view = insert_tensor(view).unwrap();
        let mut base_addr = 0usize;
        let mut view_addr = 0usize;
        // SAFETY: `&mut base_addr` and `&mut view_addr` are aligned and writable for one `usize`.
        assert_eq!(unsafe { fire_tensor_data_ptr(h_base, &mut base_addr) }, 0);
        assert_eq!(unsafe { fire_tensor_data_ptr(h_view, &mut view_addr) }, 0);
        assert_ne!(base_addr, 0);
        assert_eq!(view_addr, base_addr + 3 * std::mem::size_of::<f32>());

        // SAFETY: Null `out_ptr` is rejected cleanly before writing.
        assert_eq!(unsafe { fire_tensor_data_ptr(h_view, ptr::null_mut()) }, -1);
        remove_tensor(h_view).unwrap();
        remove_tensor(h_base).unwrap();
    }
}
