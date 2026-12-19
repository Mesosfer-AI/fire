//! Self-contained host-RAM ROCm HIP simulator for non-hardware dispatcher testing.

use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_uint, c_void, CStr};
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use fire_types::FireResult;

use crate::cuda::ops_dispatch::mock_math;
use crate::rocm::driver::{
    HipDevicePtr, HipError, HipFunction, HipModule, HipRuntimeSymbols, HipStream, HipblasHandle,
    HipblasOperation, HipblasStatus, HipblasSymbols, LoadedHipDriver, LoadedHipblas, HIPBLAS_OP_N,
    HIPBLAS_STATUS_SUCCESS, HIP_ERROR_INVALID_DEVICE, HIP_SUCCESS,
};
use crate::rocm::hiprtc::{
    HiprtcCompiler, HiprtcProgram, HiprtcResult, HiprtcSymbols, HIPRTC_SUCCESS,
};
use crate::rocm::RocmContext;

const MOCK_ROCM_MAX_DEVICES: c_int = 1024;
const MOCK_POISON: u8 = 0xCD;

static NEXT_VRAM_ADDR: AtomicUsize = AtomicUsize::new(0x5000_0000);
static NEXT_HANDLE: AtomicUsize = AtomicUsize::new(0x9000);
static LAUNCH_COUNT: AtomicUsize = AtomicUsize::new(0);

fn vram_table() -> &'static Mutex<HashMap<usize, Vec<u8>>> {
    static TABLE: OnceLock<Mutex<HashMap<usize, Vec<u8>>>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn func_table() -> &'static Mutex<HashMap<usize, String>> {
    static FUNCS: OnceLock<Mutex<HashMap<usize, String>>> = OnceLock::new();
    FUNCS.get_or_init(|| Mutex::new(HashMap::new()))
}

pub(super) fn launch_count() -> usize {
    LAUNCH_COUNT.load(Ordering::Relaxed)
}

/// Reads a typed argument from HIP `kernel_params[index]`.
///
/// # Safety
/// `params` must point to an array of at least `index + 1` valid argument pointers matching `T`.
pub(super) unsafe fn read_arg<T: Copy>(params: *mut *mut c_void, index: usize) -> Option<T> {
    if params.is_null() {
        return None;
    }
    // SAFETY: Caller guarantees `params` has at least `index + 1` elements.
    let slot = unsafe { *params.add(index) };
    if slot.is_null() {
        return None;
    }
    // SAFETY: `slot` is non-null and points to a stack value of type `T`.
    Some(unsafe { ptr::read_unaligned(slot.cast::<T>()) })
}

pub(super) fn clone_vram(ptr_val: HipDevicePtr) -> Option<Vec<u8>> {
    let key = ptr_val as usize;
    if key == 0 {
        return None;
    }
    vram_table()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&key)
        .cloned()
}

pub(super) fn write_vram(ptr_val: HipDevicePtr, data: &[u8]) {
    let key = ptr_val as usize;
    if key == 0 || data.is_empty() {
        return;
    }
    let mut table = vram_table().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(buf) = table.get_mut(&key) {
        let n = data.len().min(buf.len());
        buf[..n].copy_from_slice(&data[..n]);
    }
}

unsafe extern "C" fn mock_hip_init(_flags: c_uint) -> HipError {
    HIP_SUCCESS
}

unsafe extern "C" fn mock_hip_get_device_count(count: *mut c_int) -> HipError {
    if count.is_null() {
        return 1;
    }
    // SAFETY: Checked non-null.
    unsafe { *count = MOCK_ROCM_MAX_DEVICES };
    HIP_SUCCESS
}

unsafe extern "C" fn mock_hip_set_device(device_id: c_int) -> HipError {
    if (0..MOCK_ROCM_MAX_DEVICES).contains(&device_id) {
        HIP_SUCCESS
    } else {
        HIP_ERROR_INVALID_DEVICE
    }
}

unsafe extern "C" fn mock_hip_device_get_name(
    name: *mut c_char,
    len: c_int,
    device: c_int,
) -> HipError {
    if name.is_null() || len <= 0 || !(0..MOCK_ROCM_MAX_DEVICES).contains(&device) {
        return HIP_ERROR_INVALID_DEVICE;
    }
    let label = b"Mock ROCm GPU\0";
    let n = label.len().min(len as usize);
    // SAFETY: `name` has at least `len` writable bytes and `n <= len`.
    unsafe {
        ptr::copy_nonoverlapping(label.as_ptr(), name.cast::<u8>(), n);
    }
    HIP_SUCCESS
}

unsafe extern "C" fn mock_hip_driver_get_version(ver: *mut c_int) -> HipError {
    if ver.is_null() {
        return 1;
    }
    // SAFETY: Checked non-null.
    unsafe { *ver = 60200 };
    HIP_SUCCESS
}

unsafe extern "C" fn mock_hip_mem_get_info(free: *mut usize, total: *mut usize) -> HipError {
    let bytes: usize = if usize::BITS >= 64 {
        24 * 1024 * 1024 * 1024
    } else {
        1024 * 1024 * 1024
    };
    if !free.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *free = bytes };
    }
    if !total.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *total = bytes };
    }
    HIP_SUCCESS
}

unsafe extern "C" fn mock_hip_malloc(out_ptr: *mut HipDevicePtr, size: usize) -> HipError {
    if out_ptr.is_null() || size == 0 {
        return 1;
    }
    let addr = NEXT_VRAM_ADDR.fetch_add(0x10_0000, Ordering::Relaxed);
    vram_table()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(addr, vec![MOCK_POISON; size]);
    // SAFETY: Checked non-null.
    unsafe { *out_ptr = addr as HipDevicePtr };
    HIP_SUCCESS
}

unsafe extern "C" fn mock_hip_free(dev_ptr: HipDevicePtr) -> HipError {
    if dev_ptr.is_null() {
        return HIP_SUCCESS;
    }
    if vram_table()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&(dev_ptr as usize))
        .is_some()
    {
        HIP_SUCCESS
    } else {
        1
    }
}

unsafe extern "C" fn mock_hip_memcpy_htod_async(
    dst_device: HipDevicePtr,
    src_host: *const c_void,
    size_bytes: usize,
    _stream: HipStream,
) -> HipError {
    if src_host.is_null() && size_bytes > 0 {
        return 1;
    }
    let mut table = vram_table().lock().unwrap_or_else(|e| e.into_inner());
    let Some(buf) = table.get_mut(&(dst_device as usize)) else {
        return 1;
    };
    if size_bytes > buf.len() {
        return 1;
    }
    if size_bytes > 0 {
        // SAFETY: `src_host` is non-null with `size_bytes` readable bytes; `buf` fits.
        unsafe {
            ptr::copy_nonoverlapping(src_host.cast::<u8>(), buf.as_mut_ptr(), size_bytes);
        }
    }
    HIP_SUCCESS
}

unsafe extern "C" fn mock_hip_memcpy_dtoh_async(
    dst_host: *mut c_void,
    src_device: HipDevicePtr,
    size_bytes: usize,
    _stream: HipStream,
) -> HipError {
    if dst_host.is_null() && size_bytes > 0 {
        return 1;
    }
    let table = vram_table().lock().unwrap_or_else(|e| e.into_inner());
    let Some(buf) = table.get(&(src_device as usize)) else {
        return 1;
    };
    if size_bytes > buf.len() {
        return 1;
    }
    if size_bytes > 0 {
        // SAFETY: `dst_host` is non-null with `size_bytes` writable bytes; `buf` fits.
        unsafe {
            ptr::copy_nonoverlapping(buf.as_ptr(), dst_host.cast::<u8>(), size_bytes);
        }
    }
    HIP_SUCCESS
}

unsafe extern "C" fn mock_hip_memcpy_dtod_async(
    dst_device: HipDevicePtr,
    src_device: HipDevicePtr,
    size_bytes: usize,
    _stream: HipStream,
) -> HipError {
    let mut table = vram_table().lock().unwrap_or_else(|e| e.into_inner());
    let Some(src_copy) = table
        .get(&(src_device as usize))
        .and_then(|s| s.get(..size_bytes).map(|sl| sl.to_vec()))
    else {
        return 1;
    };
    let Some(dst_buf) = table.get_mut(&(dst_device as usize)) else {
        return 1;
    };
    if size_bytes > dst_buf.len() {
        return 1;
    }
    dst_buf[..size_bytes].copy_from_slice(&src_copy);
    HIP_SUCCESS
}

unsafe extern "C" fn mock_hip_memset_d8_async(
    dst_device: HipDevicePtr,
    value: u8,
    count: usize,
    _stream: HipStream,
) -> HipError {
    let mut table = vram_table().lock().unwrap_or_else(|e| e.into_inner());
    let Some(buf) = table.get_mut(&(dst_device as usize)) else {
        return 1;
    };
    if count > buf.len() {
        return 1;
    }
    buf[..count].fill(value);
    HIP_SUCCESS
}

unsafe extern "C" fn mock_hip_stream_create(stream: *mut HipStream) -> HipError {
    if stream.is_null() {
        return 1;
    }
    let id = NEXT_HANDLE.fetch_add(16, Ordering::Relaxed);
    // SAFETY: Checked non-null.
    unsafe { *stream = id as HipStream };
    HIP_SUCCESS
}

unsafe extern "C" fn mock_hip_stream_destroy(stream: HipStream) -> HipError {
    if stream.is_null() {
        1
    } else {
        HIP_SUCCESS
    }
}

unsafe extern "C" fn mock_hip_stream_synchronize(stream: HipStream) -> HipError {
    if stream.is_null() {
        1
    } else {
        HIP_SUCCESS
    }
}

unsafe extern "C" fn mock_hip_module_load_data(
    module: *mut HipModule,
    image: *const c_void,
) -> HipError {
    if module.is_null() || image.is_null() {
        return 1;
    }
    let id = NEXT_HANDLE.fetch_add(16, Ordering::Relaxed);
    // SAFETY: Checked non-null.
    unsafe { *module = id as HipModule };
    HIP_SUCCESS
}

unsafe extern "C" fn mock_hip_module_unload(module: HipModule) -> HipError {
    if module.is_null() {
        1
    } else {
        HIP_SUCCESS
    }
}

unsafe extern "C" fn mock_hip_module_get_function(
    function: *mut HipFunction,
    module: HipModule,
    name: *const c_char,
) -> HipError {
    if function.is_null() || module.is_null() || name.is_null() {
        return 1;
    }
    // SAFETY: `name` is a valid NUL-terminated C string passed by `RocmContext::load_module_and_function`.
    let kname = unsafe { CStr::from_ptr(name) }
        .to_string_lossy()
        .into_owned();
    let id = NEXT_HANDLE.fetch_add(16, Ordering::Relaxed);
    func_table()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(id, kname);
    // SAFETY: Checked non-null.
    unsafe { *function = id as HipFunction };
    HIP_SUCCESS
}

/// Simulates all 16 HIP kernels against host-RAM VRAM tables using shared `mock_math`.
///
/// # Safety
/// `params` must conform to the exact HIP kernel parameter layout for `kernel_name`.
unsafe fn simulate_hip_kernel(kernel_name: &str, params: *mut *mut c_void) {
    match kernel_name {
        "fire_hip_unary" => {
            // SAFETY: `fire_hip_unary` passes 6 typed args.
            let (Some(x_ptr), Some(out_ptr), Some(x_off), Some(n), Some(op), Some(dt)) = (unsafe {
                (
                    read_arg::<HipDevicePtr>(params, 0),
                    read_arg::<HipDevicePtr>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u32>(params, 4),
                    read_arg::<i32>(params, 5),
                )
            }) else {
                return;
            };
            if let Some(x) = clone_vram(x_ptr) {
                let n_u = n as usize;
                let mut out =
                    vec![0u8; n_u.saturating_mul(mock_math::elem_bytes_for_float_code(dt))];
                mock_math::eval_unary(&x, &mut out, x_off as usize, n_u, op, dt);
                write_vram(out_ptr, &out);
            }
        }
        "fire_hip_binary_dense" => {
            // SAFETY: `fire_hip_binary_dense` passes 8 typed args.
            let (
                Some(a_ptr),
                Some(b_ptr),
                Some(out_ptr),
                Some(a_off),
                Some(b_off),
                Some(n),
                Some(op),
                Some(dt),
            ) = (unsafe {
                (
                    read_arg::<HipDevicePtr>(params, 0),
                    read_arg::<HipDevicePtr>(params, 1),
                    read_arg::<HipDevicePtr>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<u32>(params, 6),
                    read_arg::<i32>(params, 7),
                )
            })
            else {
                return;
            };
            if let (Some(a), Some(b)) = (clone_vram(a_ptr), clone_vram(b_ptr)) {
                let n_u = n as usize;
                let mut out =
                    vec![0u8; n_u.saturating_mul(mock_math::elem_bytes_for_float_code(dt))];
                mock_math::eval_binary_dense(
                    &a,
                    &b,
                    &mut out,
                    a_off as usize,
                    b_off as usize,
                    n_u,
                    op,
                    dt,
                );
                write_vram(out_ptr, &out);
            }
        }
        "fire_hip_matmul_tiled" => {
            // SAFETY: `fire_hip_matmul_tiled` passes 10 typed args.
            let (
                Some(a_ptr),
                Some(b_ptr),
                Some(c_ptr),
                Some(a_off),
                Some(b_off),
                Some(batch),
                Some(m),
                Some(k),
                Some(n),
                Some(dt),
            ) = (unsafe {
                (
                    read_arg::<HipDevicePtr>(params, 0),
                    read_arg::<HipDevicePtr>(params, 1),
                    read_arg::<HipDevicePtr>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u32>(params, 5),
                    read_arg::<u32>(params, 6),
                    read_arg::<u32>(params, 7),
                    read_arg::<u32>(params, 8),
                    read_arg::<i32>(params, 9),
                )
            })
            else {
                return;
            };
            let a = clone_vram(a_ptr).unwrap_or_default();
            let b = clone_vram(b_ptr).unwrap_or_default();
            let out_elems = (batch as usize)
                .saturating_mul(m as usize)
                .saturating_mul(n as usize);
            let mut c =
                vec![0u8; out_elems.saturating_mul(mock_math::elem_bytes_for_float_code(dt))];
            mock_math::eval_matmul_tiled(
                &a,
                &b,
                &mut c,
                a_off as usize,
                b_off as usize,
                batch as usize,
                m as usize,
                k as usize,
                n as usize,
                dt,
            );
            write_vram(c_ptr, &c);
        }
        "fire_hip_softmax" => {
            // SAFETY: `fire_hip_softmax` passes 8 typed args.
            let (
                Some(x_ptr),
                Some(out_ptr),
                Some(x_off),
                Some(outer),
                Some(axis),
                Some(inner),
                Some(log_mode),
                Some(dt),
            ) = (unsafe {
                (
                    read_arg::<HipDevicePtr>(params, 0),
                    read_arg::<HipDevicePtr>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<i32>(params, 6),
                    read_arg::<i32>(params, 7),
                )
            })
            else {
                return;
            };
            if let Some(x) = clone_vram(x_ptr) {
                let out_elems = (outer as usize)
                    .saturating_mul(axis as usize)
                    .saturating_mul(inner as usize);
                let mut out =
                    vec![0u8; out_elems.saturating_mul(mock_math::elem_bytes_for_float_code(dt))];
                mock_math::eval_softmax(
                    &x,
                    &mut out,
                    x_off as usize,
                    outer as usize,
                    axis as usize,
                    inner as usize,
                    log_mode != 0,
                    dt,
                );
                write_vram(out_ptr, &out);
            }
        }
        "fire_hip_rms_norm" => {
            // SAFETY: `fire_hip_rms_norm` passes 10 typed args.
            let (
                Some(x_ptr),
                Some(w_ptr),
                Some(out_ptr),
                Some(x_off),
                Some(w_off),
                Some(rows),
                Some(dim),
                Some(eps),
                Some(has_w),
                Some(dt),
            ) = (unsafe {
                (
                    read_arg::<HipDevicePtr>(params, 0),
                    read_arg::<HipDevicePtr>(params, 1),
                    read_arg::<HipDevicePtr>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<u64>(params, 6),
                    read_arg::<f32>(params, 7),
                    read_arg::<i32>(params, 8),
                    read_arg::<i32>(params, 9),
                )
            })
            else {
                return;
            };
            if let Some(x) = clone_vram(x_ptr) {
                let w = if has_w != 0 { clone_vram(w_ptr) } else { None };
                let out_elems = (rows as usize).saturating_mul(dim as usize);
                let mut out =
                    vec![0u8; out_elems.saturating_mul(mock_math::elem_bytes_for_float_code(dt))];
                mock_math::eval_rms_norm(
                    &x,
                    w.as_deref(),
                    &mut out,
                    x_off as usize,
                    w_off as usize,
                    rows as usize,
                    dim as usize,
                    eps,
                    dt,
                );
                write_vram(out_ptr, &out);
            }
        }
        "fire_hip_layer_norm_fwd" => {
            // SAFETY: `fire_hip_layer_norm_fwd` passes 12 typed args.
            let (
                Some(x_ptr),
                Some(w_ptr),
                Some(b_ptr),
                Some(out_ptr),
                Some(mean_ptr),
                Some(rstd_ptr),
                Some(rows),
                Some(dim),
                Some(eps),
                Some(has_w),
                Some(has_b),
                Some(dt),
            ) = (unsafe {
                (
                    read_arg::<HipDevicePtr>(params, 0),
                    read_arg::<HipDevicePtr>(params, 1),
                    read_arg::<HipDevicePtr>(params, 2),
                    read_arg::<HipDevicePtr>(params, 3),
                    read_arg::<HipDevicePtr>(params, 4),
                    read_arg::<HipDevicePtr>(params, 5),
                    read_arg::<u64>(params, 6),
                    read_arg::<u64>(params, 7),
                    read_arg::<f32>(params, 8),
                    read_arg::<i32>(params, 9),
                    read_arg::<i32>(params, 10),
                    read_arg::<i32>(params, 11),
                )
            })
            else {
                return;
            };
            if let Some(x) = clone_vram(x_ptr) {
                let w = if has_w != 0 { clone_vram(w_ptr) } else { None };
                let b = if has_b != 0 { clone_vram(b_ptr) } else { None };
                let rows_u = rows as usize;
                let dim_u = dim as usize;
                let mut out = vec![
                    0u8;
                    rows_u
                        .saturating_mul(dim_u)
                        .saturating_mul(mock_math::elem_bytes_for_float_code(dt))
                ];
                let mut mean_buf = (!mean_ptr.is_null()).then(|| vec![0u8; rows_u * 4]);
                let mut rstd_buf = (!rstd_ptr.is_null()).then(|| vec![0u8; rows_u * 4]);
                mock_math::eval_layer_norm(
                    &x,
                    w.as_deref(),
                    b.as_deref(),
                    &mut out,
                    mean_buf.as_deref_mut(),
                    rstd_buf.as_deref_mut(),
                    0,
                    0,
                    0,
                    rows_u,
                    dim_u,
                    eps,
                    dt,
                );
                write_vram(out_ptr, &out);
                if let Some(mb) = mean_buf.as_deref() {
                    write_vram(mean_ptr, mb);
                }
                if let Some(rb) = rstd_buf.as_deref() {
                    write_vram(rstd_ptr, rb);
                }
            }
        }
        "fire_hip_reduce_axis" => {
            // SAFETY: `fire_hip_reduce_axis` passes 8 typed args.
            let (
                Some(x_ptr),
                Some(out_ptr),
                Some(x_off),
                Some(outer),
                Some(axis),
                Some(inner),
                Some(op),
                Some(dt),
            ) = (unsafe {
                (
                    read_arg::<HipDevicePtr>(params, 0),
                    read_arg::<HipDevicePtr>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<u32>(params, 6),
                    read_arg::<i32>(params, 7),
                )
            })
            else {
                return;
            };
            if axis == 0 {
                return;
            }
            let x = clone_vram(x_ptr).unwrap_or_default();
            let out_elems = (outer as usize).saturating_mul(inner as usize);
            let mut out =
                vec![0u8; out_elems.saturating_mul(mock_math::elem_bytes_for_float_code(dt))];
            mock_math::eval_reduce_axis(
                &x,
                &mut out,
                x_off as usize,
                outer as usize,
                axis as usize,
                inner as usize,
                op,
                dt,
            );
            write_vram(out_ptr, &out);
        }
        "fire_hip_int4_linear" => {
            // SAFETY: `fire_hip_int4_linear` passes 13 typed args.
            let (
                Some(x_ptr),
                Some(w_ptr),
                Some(s_ptr),
                Some(z_ptr),
                Some(b_ptr),
                Some(out_ptr),
                Some(m),
                Some(k),
                Some(n),
                Some(g),
                Some(has_z),
                Some(has_b),
                Some(dt),
            ) = (unsafe {
                (
                    read_arg::<HipDevicePtr>(params, 0),
                    read_arg::<HipDevicePtr>(params, 1),
                    read_arg::<HipDevicePtr>(params, 2),
                    read_arg::<HipDevicePtr>(params, 3),
                    read_arg::<HipDevicePtr>(params, 4),
                    read_arg::<HipDevicePtr>(params, 5),
                    read_arg::<u32>(params, 6),
                    read_arg::<u32>(params, 7),
                    read_arg::<u32>(params, 8),
                    read_arg::<u32>(params, 9),
                    read_arg::<i32>(params, 10),
                    read_arg::<i32>(params, 11),
                    read_arg::<i32>(params, 12),
                )
            })
            else {
                return;
            };
            if let (Some(x), Some(w), Some(s)) =
                (clone_vram(x_ptr), clone_vram(w_ptr), clone_vram(s_ptr))
            {
                let z = if has_z != 0 { clone_vram(z_ptr) } else { None };
                let b = if has_b != 0 { clone_vram(b_ptr) } else { None };
                let k_u = k as usize;
                let g_u = g as usize;
                let packed_cols = k_u.div_ceil(2);
                let num_groups = if g_u > 0 { k_u.div_ceil(g_u) } else { 0 };
                let out_elems = (m as usize).saturating_mul(n as usize);
                let mut out =
                    vec![0u8; out_elems.saturating_mul(mock_math::elem_bytes_for_float_code(dt))];
                mock_math::eval_int4_linear(
                    &x,
                    &w,
                    &s,
                    None,
                    z.as_deref(),
                    b.as_deref(),
                    &mut out,
                    0,
                    0,
                    0,
                    0,
                    0,
                    m as usize,
                    n as usize,
                    k_u,
                    packed_cols,
                    g_u,
                    num_groups,
                    dt,
                );
                write_vram(out_ptr, &out);
            }
        }
        "fire_hip_nf4_linear" => {
            // SAFETY: `fire_hip_nf4_linear` passes 11 typed args.
            let (
                Some(x_ptr),
                Some(w_ptr),
                Some(abs_ptr),
                Some(b_ptr),
                Some(out_ptr),
                Some(m),
                Some(k),
                Some(n),
                Some(g),
                Some(has_b),
                Some(dt),
            ) = (unsafe {
                (
                    read_arg::<HipDevicePtr>(params, 0),
                    read_arg::<HipDevicePtr>(params, 1),
                    read_arg::<HipDevicePtr>(params, 2),
                    read_arg::<HipDevicePtr>(params, 3),
                    read_arg::<HipDevicePtr>(params, 4),
                    read_arg::<u32>(params, 5),
                    read_arg::<u32>(params, 6),
                    read_arg::<u32>(params, 7),
                    read_arg::<u32>(params, 8),
                    read_arg::<i32>(params, 9),
                    read_arg::<i32>(params, 10),
                )
            })
            else {
                return;
            };
            if let (Some(x), Some(w), Some(abs)) =
                (clone_vram(x_ptr), clone_vram(w_ptr), clone_vram(abs_ptr))
            {
                let b = if has_b != 0 { clone_vram(b_ptr) } else { None };
                let out_elems = (m as usize).saturating_mul(n as usize);
                let mut out =
                    vec![0u8; out_elems.saturating_mul(mock_math::elem_bytes_for_float_code(dt))];
                mock_math::eval_nf4_linear(
                    &x,
                    &w,
                    &abs,
                    None,
                    b.as_deref(),
                    &mut out,
                    0,
                    0,
                    0,
                    0,
                    0,
                    m as usize,
                    n as usize,
                    k as usize,
                    g as usize,
                    0,
                    true,
                    dt,
                );
                write_vram(out_ptr, &out);
            }
        }
        "fire_hip_fake_quantize_per_tensor" => {
            // SAFETY: `fire_hip_fake_quantize_per_tensor` passes 8 typed args.
            let (
                Some(x_ptr),
                Some(out_ptr),
                Some(n),
                Some(scale),
                Some(zp),
                Some(qmin),
                Some(qmax),
                Some(dt),
            ) = (unsafe {
                (
                    read_arg::<HipDevicePtr>(params, 0),
                    read_arg::<HipDevicePtr>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<f32>(params, 3),
                    read_arg::<i32>(params, 4),
                    read_arg::<i32>(params, 5),
                    read_arg::<i32>(params, 6),
                    read_arg::<i32>(params, 7),
                )
            })
            else {
                return;
            };
            if let Some(x) = clone_vram(x_ptr) {
                let n_u = n as usize;
                let mut out =
                    vec![0u8; n_u.saturating_mul(mock_math::elem_bytes_for_float_code(dt))];
                mock_math::eval_fake_quantize_per_tensor(
                    &x, &mut out, None, 0, n_u, scale, zp, qmin, qmax, dt,
                );
                write_vram(out_ptr, &out);
            }
        }
        "fire_hip_cdist_fwd" => {
            // SAFETY: `fire_hip_cdist_fwd` passes 9 typed args.
            let (
                Some(x1_ptr),
                Some(x2_ptr),
                Some(out_ptr),
                Some(batch),
                Some(p_len),
                Some(r_len),
                Some(d),
                Some(p_norm),
                Some(dt),
            ) = (unsafe {
                (
                    read_arg::<HipDevicePtr>(params, 0),
                    read_arg::<HipDevicePtr>(params, 1),
                    read_arg::<HipDevicePtr>(params, 2),
                    read_arg::<u32>(params, 3),
                    read_arg::<u32>(params, 4),
                    read_arg::<u32>(params, 5),
                    read_arg::<u32>(params, 6),
                    read_arg::<f32>(params, 7),
                    read_arg::<i32>(params, 8),
                )
            })
            else {
                return;
            };
            let x1 = clone_vram(x1_ptr).unwrap_or_default();
            let x2 = clone_vram(x2_ptr).unwrap_or_default();
            let out_elems = (batch as usize)
                .saturating_mul(p_len as usize)
                .saturating_mul(r_len as usize);
            let mut out =
                vec![0u8; out_elems.saturating_mul(mock_math::elem_bytes_for_float_code(dt))];
            mock_math::eval_cdist(
                &x1,
                &x2,
                &mut out,
                0,
                0,
                batch as usize,
                p_len as usize,
                r_len as usize,
                d as usize,
                p_norm,
                dt,
            );
            write_vram(out_ptr, &out);
        }
        "fire_hip_special_unary" => {
            // SAFETY: `fire_hip_special_unary` passes 5 typed args.
            let (Some(x_ptr), Some(out_ptr), Some(n), Some(op), Some(dt)) = (unsafe {
                (
                    read_arg::<HipDevicePtr>(params, 0),
                    read_arg::<HipDevicePtr>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u32>(params, 3),
                    read_arg::<i32>(params, 4),
                )
            }) else {
                return;
            };
            if let Some(x) = clone_vram(x_ptr) {
                let n_u = n as usize;
                let mut out =
                    vec![0u8; n_u.saturating_mul(mock_math::elem_bytes_for_float_code(dt))];
                mock_math::eval_rocm_special_unary(&x, &mut out, n_u, op, dt);
                write_vram(out_ptr, &out);
            }
        }
        "fire_hip_special_binary" => {
            // SAFETY: `fire_hip_special_binary` passes 6 typed args.
            let (Some(a_ptr), Some(b_ptr), Some(out_ptr), Some(n), Some(op), Some(dt)) = (unsafe {
                (
                    read_arg::<HipDevicePtr>(params, 0),
                    read_arg::<HipDevicePtr>(params, 1),
                    read_arg::<HipDevicePtr>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u32>(params, 4),
                    read_arg::<i32>(params, 5),
                )
            }) else {
                return;
            };
            if let (Some(a), Some(b)) = (clone_vram(a_ptr), clone_vram(b_ptr)) {
                let n_u = n as usize;
                let mut out =
                    vec![0u8; n_u.saturating_mul(mock_math::elem_bytes_for_float_code(dt))];
                mock_math::eval_rocm_special_binary(&a, &b, &mut out, n_u, op, dt);
                write_vram(out_ptr, &out);
            }
        }
        "fire_hip_bitwise_int" => {
            // SAFETY: `fire_hip_bitwise_int` passes 5 typed args.
            let (Some(a_ptr), Some(b_ptr), Some(out_ptr), Some(n), Some(op)) = (unsafe {
                (
                    read_arg::<HipDevicePtr>(params, 0),
                    read_arg::<HipDevicePtr>(params, 1),
                    read_arg::<HipDevicePtr>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u32>(params, 4),
                )
            }) else {
                return;
            };
            if let Some(a) = clone_vram(a_ptr) {
                let b = clone_vram(b_ptr);
                let n_u = n as usize;
                let mut out = vec![0u8; n_u.saturating_mul(8)];
                mock_math::eval_bitwise_int(&a, b.as_deref(), &mut out, 0, 0, n_u, op, 1);
                write_vram(out_ptr, &out);
            }
        }
        "fire_hip_searchsorted" => {
            // SAFETY: `fire_hip_searchsorted` passes 9 typed args.
            let (
                Some(seq_ptr),
                Some(val_ptr),
                Some(out_ptr),
                Some(batch),
                Some(seq_len),
                Some(num_values),
                Some(seq_is_1d),
                Some(right),
                Some(dt),
            ) = (unsafe {
                (
                    read_arg::<HipDevicePtr>(params, 0),
                    read_arg::<HipDevicePtr>(params, 1),
                    read_arg::<HipDevicePtr>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<i32>(params, 6),
                    read_arg::<i32>(params, 7),
                    read_arg::<i32>(params, 8),
                )
            })
            else {
                return;
            };
            let s = clone_vram(seq_ptr).unwrap_or_default();
            if let Some(v) = clone_vram(val_ptr) {
                let batch_u = batch as usize;
                let total = batch_u.saturating_mul(num_values as usize);
                let mut out = vec![0u8; total.saturating_mul(4)];
                let sorted_rows = if seq_is_1d != 0 { 1 } else { batch_u };
                mock_math::eval_searchsorted(
                    &s,
                    &v,
                    &mut out,
                    0,
                    0,
                    batch_u,
                    sorted_rows,
                    seq_len as usize,
                    num_values as usize,
                    right != 0,
                    dt,
                );
                write_vram(out_ptr, &out);
            }
        }
        "fire_hip_masked_reduce" => {
            // SAFETY: `fire_hip_masked_reduce` passes 8 typed args.
            let (
                Some(x_ptr),
                Some(m_ptr),
                Some(out_ptr),
                Some(outer),
                Some(axis),
                Some(inner),
                Some(op),
                Some(dt),
            ) = (unsafe {
                (
                    read_arg::<HipDevicePtr>(params, 0),
                    read_arg::<HipDevicePtr>(params, 1),
                    read_arg::<HipDevicePtr>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<u32>(params, 6),
                    read_arg::<i32>(params, 7),
                )
            })
            else {
                return;
            };
            let x = clone_vram(x_ptr).unwrap_or_default();
            let m = clone_vram(m_ptr).unwrap_or_default();
            let out_elems = (outer as usize).saturating_mul(inner as usize);
            let mut out =
                vec![0u8; out_elems.saturating_mul(mock_math::elem_bytes_for_float_code(dt))];
            mock_math::eval_masked_reduce(
                &x,
                &m,
                &mut out,
                0,
                0,
                outer as usize,
                axis as usize,
                inner as usize,
                op,
                true,
                dt,
            );
            write_vram(out_ptr, &out);
        }
        other => {
            // SAFETY: Forwarding validated kernel_params pointer to dtype17 simulator.
            unsafe { super::mock_runtime_dtype17::simulate_dtype17_kernel(other, params) };
        }
    }
}

unsafe extern "C" fn mock_hip_module_launch_kernel(
    f: HipFunction,
    grid_dim_x: c_uint,
    grid_dim_y: c_uint,
    grid_dim_z: c_uint,
    block_dim_x: c_uint,
    block_dim_y: c_uint,
    block_dim_z: c_uint,
    _shared_mem_bytes: c_uint,
    _stream: HipStream,
    kernel_params: *mut *mut c_void,
    _extra: *mut *mut c_void,
) -> HipError {
    if f.is_null()
        || grid_dim_x == 0
        || grid_dim_y == 0
        || grid_dim_z == 0
        || block_dim_x == 0
        || block_dim_y == 0
        || block_dim_z == 0
    {
        return 1;
    }
    LAUNCH_COUNT.fetch_add(1, Ordering::Relaxed);
    let kname = func_table()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&(f as usize))
        .cloned();
    if let Some(name) = kname {
        // SAFETY: `kernel_params` adheres to `name`'s ABI as marshaled by `RocmContext::launch_*`.
        unsafe { simulate_hip_kernel(&name, kernel_params) };
    }
    HIP_SUCCESS
}

unsafe extern "C" fn mock_hiprtc_create(
    prog: *mut HiprtcProgram,
    _src: *const c_char,
    _name: *const c_char,
    _nh: c_int,
    _h: *const *const c_char,
    _inc: *const *const c_char,
) -> HiprtcResult {
    if prog.is_null() {
        return 1;
    }
    // SAFETY: Checked non-null.
    unsafe { *prog = 0x66usize as HiprtcProgram };
    HIPRTC_SUCCESS
}

unsafe extern "C" fn mock_hiprtc_compile(
    _prog: HiprtcProgram,
    _n: c_int,
    _opts: *const *const c_char,
) -> HiprtcResult {
    HIPRTC_SUCCESS
}

unsafe extern "C" fn mock_hiprtc_code_size(_prog: HiprtcProgram, sz: *mut usize) -> HiprtcResult {
    if sz.is_null() {
        return 1;
    }
    // SAFETY: Checked non-null.
    unsafe { *sz = 8 };
    HIPRTC_SUCCESS
}

unsafe extern "C" fn mock_hiprtc_code(_prog: HiprtcProgram, buf: *mut c_char) -> HiprtcResult {
    if buf.is_null() {
        return 1;
    }
    let hsaco = b"\x7fELFHSAC";
    // SAFETY: Caller allocated 8 bytes matching `mock_hiprtc_code_size`.
    unsafe {
        ptr::copy_nonoverlapping(hsaco.as_ptr(), buf.cast::<u8>(), hsaco.len());
    }
    HIPRTC_SUCCESS
}

unsafe extern "C" fn mock_hiprtc_log_size(_prog: HiprtcProgram, sz: *mut usize) -> HiprtcResult {
    if sz.is_null() {
        return 1;
    }
    // SAFETY: Checked non-null.
    unsafe { *sz = 0 };
    HIPRTC_SUCCESS
}

unsafe extern "C" fn mock_hiprtc_log(_prog: HiprtcProgram, _buf: *mut c_char) -> HiprtcResult {
    HIPRTC_SUCCESS
}

unsafe extern "C" fn mock_hiprtc_destroy(prog: *mut HiprtcProgram) -> HiprtcResult {
    if prog.is_null() {
        return 1;
    }
    // SAFETY: Checked non-null.
    unsafe { *prog = ptr::null_mut() };
    HIPRTC_SUCCESS
}

unsafe extern "C" fn mock_hipblas_create(handle: *mut HipblasHandle) -> HipblasStatus {
    if handle.is_null() {
        return 1;
    }
    let id = NEXT_HANDLE.fetch_add(16, Ordering::Relaxed);
    // SAFETY: Checked non-null.
    unsafe { *handle = id as HipblasHandle };
    HIPBLAS_STATUS_SUCCESS
}

unsafe extern "C" fn mock_hipblas_destroy(handle: HipblasHandle) -> HipblasStatus {
    if handle.is_null() {
        1
    } else {
        HIPBLAS_STATUS_SUCCESS
    }
}

unsafe extern "C" fn mock_hipblas_set_stream(
    handle: HipblasHandle,
    stream: HipStream,
) -> HipblasStatus {
    if handle.is_null() || stream.is_null() {
        1
    } else {
        HIPBLAS_STATUS_SUCCESS
    }
}

unsafe extern "C" fn mock_hipblas_sgemm(
    handle: HipblasHandle,
    transa: HipblasOperation,
    transb: HipblasOperation,
    m_cm: c_int,
    n_cm: c_int,
    k_cm: c_int,
    alpha: *const f32,
    a_cm: *const f32,
    lda: c_int,
    b_cm: *const f32,
    ldb: c_int,
    beta: *const f32,
    c_cm: *mut f32,
    ldc: c_int,
) -> HipblasStatus {
    if handle.is_null()
        || alpha.is_null()
        || beta.is_null()
        || a_cm.is_null()
        || b_cm.is_null()
        || c_cm.is_null()
        || m_cm <= 0
        || n_cm <= 0
        || k_cm <= 0
        || lda <= 0
        || ldb <= 0
        || ldc <= 0
        || transa != HIPBLAS_OP_N
        || transb != HIPBLAS_OP_N
    {
        return 4;
    }
    LAUNCH_COUNT.fetch_add(1, Ordering::Relaxed);
    // SAFETY: `alpha` and `beta` were checked non-null.
    let (alpha_v, beta_v) = unsafe { (*alpha, *beta) };
    let b_row_ptr = a_cm.cast_mut().cast::<c_void>();
    let a_row_ptr = b_cm.cast_mut().cast::<c_void>();
    let c_row_ptr = c_cm.cast::<c_void>();
    let (Some(a_row), Some(b_row), Some(mut c_row)) = (
        clone_vram(a_row_ptr),
        clone_vram(b_row_ptr),
        clone_vram(c_row_ptr),
    ) else {
        return 1;
    };
    mock_math::eval_sgemm_row_major(
        &a_row,
        &b_row,
        &mut c_row,
        n_cm as usize,
        m_cm as usize,
        k_cm as usize,
        lda as usize,
        ldb as usize,
        ldc as usize,
        alpha_v,
        beta_v,
    );
    write_vram(c_row_ptr, &c_row);
    HIPBLAS_STATUS_SUCCESS
}

pub(super) fn new_mock_rocm_context(ordinal: usize) -> FireResult<Arc<RocmContext>> {
    let driver = Arc::new(LoadedHipDriver::from_symbols(HipRuntimeSymbols {
        hip_init: mock_hip_init,
        hip_get_device_count: mock_hip_get_device_count,
        hip_set_device: mock_hip_set_device,
        hip_device_get_name: Some(mock_hip_device_get_name),
        hip_get_device_properties: None,
        hip_driver_get_version: Some(mock_hip_driver_get_version),
        hip_mem_get_info: Some(mock_hip_mem_get_info),
        hip_malloc: mock_hip_malloc,
        hip_free: mock_hip_free,
        hip_memcpy_htod_async: mock_hip_memcpy_htod_async,
        hip_memcpy_dtoh_async: mock_hip_memcpy_dtoh_async,
        hip_memcpy_dtod_async: mock_hip_memcpy_dtod_async,
        hip_memset_d8_async: mock_hip_memset_d8_async,
        hip_stream_create: mock_hip_stream_create,
        hip_stream_destroy: mock_hip_stream_destroy,
        hip_stream_synchronize: mock_hip_stream_synchronize,
        hip_module_load_data: mock_hip_module_load_data,
        hip_module_unload: mock_hip_module_unload,
        hip_module_get_function: mock_hip_module_get_function,
        hip_module_launch_kernel: mock_hip_module_launch_kernel,
    }));
    let hiprtc = HiprtcCompiler::from_symbols(HiprtcSymbols {
        hiprtc_create_program: mock_hiprtc_create,
        hiprtc_compile_program: mock_hiprtc_compile,
        hiprtc_get_code_size: mock_hiprtc_code_size,
        hiprtc_get_code: mock_hiprtc_code,
        hiprtc_get_program_log_size: mock_hiprtc_log_size,
        hiprtc_get_program_log: mock_hiprtc_log,
        hiprtc_destroy_program: mock_hiprtc_destroy,
    });
    let hipblas = LoadedHipblas::from_symbols(HipblasSymbols {
        hipblas_create: mock_hipblas_create,
        hipblas_destroy: mock_hipblas_destroy,
        hipblas_set_stream: Some(mock_hipblas_set_stream),
        hipblas_sgemm: mock_hipblas_sgemm,
    });
    let cache_dir = std::env::temp_dir().join(format!(
        "fire_mock_rocm_cache_{}_{ordinal}",
        std::process::id()
    ));
    RocmContext::from_parts(
        ordinal,
        driver,
        Some(hiprtc),
        Some(hipblas),
        Some(cache_dir),
    )
}
