//! Host-RAM mock CUDA Driver, NVRTC, and cuBLAS runtime for non-hardware testing.

use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_uint, c_void, CStr};
use std::ptr;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use fire_types::{DType, FireResult};

use crate::cuda::driver::{
    CuContext, CuDevice, CuDevicePtr, CuFunction, CuModule, CuResult, CuStream, CublasHandle,
    CublasOperation, CublasStatus, CublasSymbols, CudaRuntimeSymbols, LoadedCublas,
    LoadedCudaDriver, TotalMemFn, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT,
    CUBLAS_GEMM_DEFAULT_TENSOR_OP, CUBLAS_OP_N, CUBLAS_OP_T, CUBLAS_STATUS_SUCCESS, CUDA_R_16BF,
    CUDA_R_16F, CUDA_R_32F, CUDA_SUCCESS,
};
use crate::cuda::nvrtc::{NvrtcCompiler, NvrtcProgram, NvrtcResult, NvrtcSymbols, NVRTC_SUCCESS};
use crate::cuda::CudaContext;

const MOCK_CUDA_MAX_DEVICES: c_int = 1024;
const MOCK_POISON: u8 = 0xCC;

static NEXT_VRAM_ADDR: AtomicU64 = AtomicU64::new(0x4000_0000);
static NEXT_HANDLE: AtomicUsize = AtomicUsize::new(0x8000);
static LAUNCH_COUNT: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static THREAD_LAUNCH_COUNT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn record_mock_launch() {
    LAUNCH_COUNT.fetch_add(1, Ordering::Relaxed);
    let _ = THREAD_LAUNCH_COUNT.try_with(|c| c.set(c.get().wrapping_add(1)));
}

fn vram_table() -> &'static Mutex<HashMap<CuDevicePtr, Vec<u8>>> {
    static TABLE: OnceLock<Mutex<HashMap<CuDevicePtr, Vec<u8>>>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn func_table() -> &'static Mutex<HashMap<usize, String>> {
    static FUNCS: OnceLock<Mutex<HashMap<usize, String>>> = OnceLock::new();
    FUNCS.get_or_init(|| Mutex::new(HashMap::new()))
}

pub(super) fn launch_count() -> usize {
    LAUNCH_COUNT.load(Ordering::Relaxed)
}

pub(super) fn thread_launch_count() -> usize {
    THREAD_LAUNCH_COUNT
        .try_with(std::cell::Cell::get)
        .unwrap_or(0)
}

/// Reads a typed argument from CUDA `kernel_params[index]`.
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

pub(super) fn clone_vram(ptr: CuDevicePtr) -> Option<Vec<u8>> {
    if ptr == 0 {
        return None;
    }
    vram_table()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&ptr)
        .cloned()
}

pub(super) fn write_vram(ptr: CuDevicePtr, data: &[u8]) {
    if ptr == 0 || data.is_empty() {
        return;
    }
    let mut table = vram_table().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(buf) = table.get_mut(&ptr) {
        let n = data.len().min(buf.len());
        buf[..n].copy_from_slice(&data[..n]);
    }
}

unsafe extern "system" fn mock_cu_init(_flags: c_uint) -> CuResult {
    CUDA_SUCCESS
}

unsafe extern "system" fn mock_cu_driver_ver(ver: *mut c_int) -> CuResult {
    if ver.is_null() {
        return 1;
    }
    // SAFETY: Checked non-null.
    unsafe { *ver = 12060 };
    CUDA_SUCCESS
}

unsafe extern "system" fn mock_cu_device_count(count: *mut c_int) -> CuResult {
    if count.is_null() {
        return 1;
    }
    // SAFETY: Checked non-null.
    unsafe { *count = MOCK_CUDA_MAX_DEVICES };
    CUDA_SUCCESS
}

unsafe extern "system" fn mock_cu_device_get(dev: *mut CuDevice, ordinal: c_int) -> CuResult {
    if dev.is_null() || !(0..MOCK_CUDA_MAX_DEVICES).contains(&ordinal) {
        return 101;
    }
    // SAFETY: Checked non-null.
    unsafe { *dev = ordinal };
    CUDA_SUCCESS
}

unsafe extern "system" fn mock_cu_device_name(
    name: *mut c_char,
    len: c_int,
    _dev: CuDevice,
) -> CuResult {
    if name.is_null() || len <= 0 {
        return 1;
    }
    let label = b"Mock CUDA GPU\0";
    let n = label.len().min(len as usize);
    // SAFETY: `name` has at least `len` writable bytes and `n <= len`.
    unsafe {
        ptr::copy_nonoverlapping(label.as_ptr(), name.cast::<u8>(), n);
    }
    CUDA_SUCCESS
}

unsafe extern "system" fn mock_cu_total_mem_v2(bytes: *mut usize, _dev: CuDevice) -> CuResult {
    if bytes.is_null() {
        return 1;
    }
    let total: usize = if usize::BITS >= 64 {
        24 * 1024 * 1024 * 1024
    } else {
        1024 * 1024 * 1024
    };
    // SAFETY: Checked non-null.
    unsafe { *bytes = total };
    CUDA_SUCCESS
}

unsafe extern "system" fn mock_cu_ctx_create(
    pctx: *mut CuContext,
    _flags: c_uint,
    _dev: CuDevice,
) -> CuResult {
    if pctx.is_null() {
        return 1;
    }
    let id = NEXT_HANDLE.fetch_add(16, Ordering::Relaxed);
    // SAFETY: Checked non-null.
    unsafe { *pctx = id as CuContext };
    CUDA_SUCCESS
}

unsafe extern "system" fn mock_cu_ctx_destroy(ctx: CuContext) -> CuResult {
    if ctx.is_null() {
        1
    } else {
        CUDA_SUCCESS
    }
}

unsafe extern "system" fn mock_cu_ctx_set_current(_ctx: CuContext) -> CuResult {
    CUDA_SUCCESS
}

unsafe extern "system" fn mock_cu_mem_alloc(dptr: *mut CuDevicePtr, bytesize: usize) -> CuResult {
    if dptr.is_null() || bytesize == 0 {
        return 1;
    }
    // Interior pointers must identify only one allocation, even for large stacks.
    let Some(span) = (bytesize as u64).checked_next_multiple_of(0x10_0000) else {
        return 1;
    };
    let Ok(addr) = NEXT_VRAM_ADDR.try_update(Ordering::Relaxed, Ordering::Relaxed, |a| {
        a.checked_add(span)
    }) else {
        return 1;
    };
    vram_table()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(addr, vec![MOCK_POISON; bytesize]);
    // SAFETY: Checked non-null.
    unsafe { *dptr = addr };
    CUDA_SUCCESS
}

unsafe extern "system" fn mock_cu_mem_free(dptr: CuDevicePtr) -> CuResult {
    if vram_table()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&dptr)
        .is_some()
    {
        CUDA_SUCCESS
    } else {
        1
    }
}

unsafe extern "system" fn mock_cu_memcpy_htod(
    dst_device: CuDevicePtr,
    src_host: *const c_void,
    byte_count: usize,
) -> CuResult {
    if src_host.is_null() && byte_count > 0 {
        return 1;
    }
    let mut table = vram_table().lock().unwrap_or_else(|e| e.into_inner());
    let Some(buf) = table.get_mut(&dst_device) else {
        return 1;
    };
    if byte_count > buf.len() {
        return 1;
    }
    if byte_count > 0 {
        // SAFETY: `src_host` is non-null with `byte_count` readable bytes; `buf` fits.
        unsafe {
            ptr::copy_nonoverlapping(src_host.cast::<u8>(), buf.as_mut_ptr(), byte_count);
        }
    }
    CUDA_SUCCESS
}

unsafe extern "system" fn mock_cu_memcpy_dtoh(
    dst_host: *mut c_void,
    src_device: CuDevicePtr,
    byte_count: usize,
) -> CuResult {
    if dst_host.is_null() && byte_count > 0 {
        return 1;
    }
    let table = vram_table().lock().unwrap_or_else(|e| e.into_inner());
    let Some(buf) = table.get(&src_device) else {
        return 1;
    };
    if byte_count > buf.len() {
        return 1;
    }
    if byte_count > 0 {
        // SAFETY: `dst_host` is non-null with `byte_count` writable bytes; `buf` fits.
        unsafe {
            ptr::copy_nonoverlapping(buf.as_ptr(), dst_host.cast::<u8>(), byte_count);
        }
    }
    CUDA_SUCCESS
}

unsafe extern "system" fn mock_cu_memcpy_dtod(
    dst_device: CuDevicePtr,
    src_device: CuDevicePtr,
    byte_count: usize,
) -> CuResult {
    let mut table = vram_table().lock().unwrap_or_else(|e| e.into_inner());
    let locate = |ptr: CuDevicePtr| {
        table.iter().find_map(|(&base, bytes)| {
            let start = usize::try_from(ptr.checked_sub(base)?).ok()?;
            let end = start.checked_add(byte_count)?;
            (end <= bytes.len()).then_some((base, start..end))
        })
    };
    let Some((src, from)) = locate(src_device) else {
        return 1;
    };
    let Some((dst, to)) = locate(dst_device) else {
        return 1;
    };
    let src_copy = table[&src][from].to_vec();
    table.get_mut(&dst).unwrap()[to].copy_from_slice(&src_copy);
    CUDA_SUCCESS
}

unsafe extern "system" fn mock_cu_memset_d8(dst_device: CuDevicePtr, uc: u8, n: usize) -> CuResult {
    let mut table = vram_table().lock().unwrap_or_else(|e| e.into_inner());
    let Some(buf) = table.get_mut(&dst_device) else {
        return 1;
    };
    if n > buf.len() {
        return 1;
    }
    buf[..n].fill(uc);
    CUDA_SUCCESS
}

unsafe extern "system" fn mock_cu_module_load_data(
    module: *mut CuModule,
    image: *const c_void,
) -> CuResult {
    if module.is_null() || image.is_null() {
        return 1;
    }
    let id = NEXT_HANDLE.fetch_add(16, Ordering::Relaxed);
    // SAFETY: Checked non-null.
    unsafe { *module = id as CuModule };
    CUDA_SUCCESS
}

unsafe extern "system" fn mock_cu_module_unload(hmod: CuModule) -> CuResult {
    if hmod.is_null() {
        1
    } else {
        CUDA_SUCCESS
    }
}

unsafe extern "system" fn mock_cu_module_get_function(
    hfunc: *mut CuFunction,
    hmod: CuModule,
    name: *const c_char,
) -> CuResult {
    if hfunc.is_null() || hmod.is_null() || name.is_null() {
        return 1;
    }
    // SAFETY: `name` is a valid NUL-terminated C string passed by `CudaContext::load_module_and_function`.
    let kname = unsafe { CStr::from_ptr(name) }
        .to_string_lossy()
        .into_owned();
    let id = NEXT_HANDLE.fetch_add(16, Ordering::Relaxed);
    func_table()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(id, kname);
    // SAFETY: Checked non-null.
    unsafe { *hfunc = id as CuFunction };
    CUDA_SUCCESS
}

unsafe extern "system" fn mock_cu_launch_kernel(
    f: CuFunction,
    grid_dim_x: c_uint,
    grid_dim_y: c_uint,
    grid_dim_z: c_uint,
    block_dim_x: c_uint,
    block_dim_y: c_uint,
    block_dim_z: c_uint,
    _shared_mem_bytes: c_uint,
    _h_stream: CuStream,
    kernel_params: *mut *mut c_void,
    _extra: *mut *mut c_void,
) -> CuResult {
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
    record_mock_launch();
    let kname = func_table()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&(f as usize))
        .cloned();
    if let Some(name) = kname {
        // SAFETY: `kernel_params` adheres to `name`'s ABI as marshaled by `CudaContext::launch_*`.
        unsafe {
            super::mock_dispatch_ext::simulate_cuda_kernel(
                &name,
                [grid_dim_x, grid_dim_y, grid_dim_z],
                kernel_params,
            )
        };
    }
    CUDA_SUCCESS
}

unsafe extern "system" fn mock_cu_stream_create(
    ph_stream: *mut CuStream,
    _flags: c_uint,
) -> CuResult {
    if ph_stream.is_null() {
        return 1;
    }
    let id = NEXT_HANDLE.fetch_add(16, Ordering::Relaxed);
    // SAFETY: Checked non-null.
    unsafe { *ph_stream = id as CuStream };
    CUDA_SUCCESS
}

unsafe extern "system" fn mock_cu_stream_destroy(h_stream: CuStream) -> CuResult {
    if h_stream.is_null() {
        1
    } else {
        CUDA_SUCCESS
    }
}

unsafe extern "system" fn mock_cu_stream_synchronize(h_stream: CuStream) -> CuResult {
    if h_stream.is_null() {
        1
    } else {
        CUDA_SUCCESS
    }
}

unsafe extern "system" fn mock_cu_ctx_synchronize() -> CuResult {
    CUDA_SUCCESS
}

unsafe extern "C" fn mock_nvrtc_create(
    prog: *mut NvrtcProgram,
    _src: *const c_char,
    _name: *const c_char,
    _nh: c_int,
    _h: *const *const c_char,
    _inc: *const *const c_char,
) -> NvrtcResult {
    if prog.is_null() {
        return 1;
    }
    // SAFETY: Checked non-null.
    unsafe { *prog = 0x55usize as NvrtcProgram };
    NVRTC_SUCCESS
}

unsafe extern "C" fn mock_nvrtc_compile(
    _prog: NvrtcProgram,
    _n: c_int,
    _opts: *const *const c_char,
) -> NvrtcResult {
    NVRTC_SUCCESS
}

unsafe extern "C" fn mock_nvrtc_ptx_size(_prog: NvrtcProgram, sz: *mut usize) -> NvrtcResult {
    if sz.is_null() {
        return 1;
    }
    // SAFETY: Checked non-null.
    unsafe { *sz = 12 };
    NVRTC_SUCCESS
}

unsafe extern "C" fn mock_nvrtc_ptx(_prog: NvrtcProgram, buf: *mut c_char) -> NvrtcResult {
    if buf.is_null() {
        return 1;
    }
    let ptx = b".version 8\n\0";
    // SAFETY: Caller allocated 12 bytes matching `mock_nvrtc_ptx_size`.
    unsafe {
        ptr::copy_nonoverlapping(ptx.as_ptr(), buf.cast::<u8>(), ptx.len());
    }
    NVRTC_SUCCESS
}

unsafe extern "C" fn mock_nvrtc_log_size(_prog: NvrtcProgram, sz: *mut usize) -> NvrtcResult {
    if sz.is_null() {
        return 1;
    }
    // SAFETY: Checked non-null.
    unsafe { *sz = 0 };
    NVRTC_SUCCESS
}

unsafe extern "C" fn mock_nvrtc_log(_prog: NvrtcProgram, _buf: *mut c_char) -> NvrtcResult {
    NVRTC_SUCCESS
}

unsafe extern "C" fn mock_nvrtc_destroy(prog: *mut NvrtcProgram) -> NvrtcResult {
    if prog.is_null() {
        return 1;
    }
    // SAFETY: Checked non-null.
    unsafe { *prog = ptr::null_mut() };
    NVRTC_SUCCESS
}

unsafe extern "system" fn mock_cublas_create(handle: *mut CublasHandle) -> CublasStatus {
    if handle.is_null() {
        return 1;
    }
    let id = NEXT_HANDLE.fetch_add(16, Ordering::Relaxed);
    // SAFETY: Checked non-null.
    unsafe { *handle = id as CublasHandle };
    CUBLAS_STATUS_SUCCESS
}

unsafe extern "system" fn mock_cublas_destroy(handle: CublasHandle) -> CublasStatus {
    if handle.is_null() {
        1
    } else {
        CUBLAS_STATUS_SUCCESS
    }
}

unsafe extern "system" fn mock_cublas_set_stream(
    handle: CublasHandle,
    stream: CuStream,
) -> CublasStatus {
    if handle.is_null() || stream.is_null() {
        1
    } else {
        CUBLAS_STATUS_SUCCESS
    }
}

pub(super) fn read_vram_slice(ptr: CuDevicePtr, byte_len: usize) -> Option<Vec<u8>> {
    if ptr == 0 {
        return None;
    }
    if byte_len == 0 {
        return Some(Vec::new());
    }
    let table = vram_table().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(buf) = table.get(&ptr) {
        return Some(buf[..byte_len.min(buf.len())].to_vec());
    }
    for (&base, buf) in table.iter() {
        if ptr >= base {
            let off = usize::try_from(ptr - base).ok()?;
            if off < buf.len() {
                let end = off.saturating_add(byte_len).min(buf.len());
                return Some(buf[off..end].to_vec());
            }
        }
    }
    None
}

pub(super) fn read_vram_at(ptr: CuDevicePtr) -> Option<Vec<u8>> {
    if ptr == 0 {
        return None;
    }
    let table = vram_table().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(buf) = table.get(&ptr) {
        return Some(buf.clone());
    }
    for (&base, buf) in table.iter() {
        if ptr >= base {
            let off = usize::try_from(ptr - base).ok()?;
            if off < buf.len() {
                return Some(buf[off..].to_vec());
            }
        }
    }
    None
}

pub(super) fn write_vram_at(ptr: CuDevicePtr, data: &[u8]) -> bool {
    if ptr == 0 {
        return false;
    }
    if data.is_empty() {
        return true;
    }
    let mut table = vram_table().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(buf) = table.get_mut(&ptr) {
        let n = data.len().min(buf.len());
        buf[..n].copy_from_slice(&data[..n]);
        return true;
    }
    for (&base, buf) in table.iter_mut() {
        if ptr >= base {
            if let Ok(off) = usize::try_from(ptr - base) {
                if off < buf.len() {
                    let n = data.len().min(buf.len() - off);
                    buf[off..off + n].copy_from_slice(&data[..n]);
                    return true;
                }
            }
        }
    }
    false
}

fn cublas_load_elem(buf: &[u8], idx: usize, dt: c_int) -> Option<f32> {
    match dt {
        CUDA_R_32F => {
            let off = idx.checked_mul(4)?;
            let bytes: [u8; 4] = buf.get(off..off + 4)?.try_into().ok()?;
            Some(f32::from_le_bytes(bytes))
        }
        CUDA_R_16F => {
            let off = idx.checked_mul(2)?;
            let bytes: [u8; 2] = buf.get(off..off + 2)?.try_into().ok()?;
            Some(DType::f16_bits_to_f32(u16::from_le_bytes(bytes)))
        }
        CUDA_R_16BF => {
            let off = idx.checked_mul(2)?;
            let bytes: [u8; 2] = buf.get(off..off + 2)?.try_into().ok()?;
            Some(DType::bf16_bits_to_f32(u16::from_le_bytes(bytes)))
        }
        _ => None,
    }
}

fn cublas_store_elem(buf: &mut [u8], idx: usize, dt: c_int, val: f32) -> bool {
    match dt {
        CUDA_R_32F => {
            let Some(off) = idx.checked_mul(4) else {
                return false;
            };
            let Some(dst) = buf.get_mut(off..off + 4) else {
                return false;
            };
            dst.copy_from_slice(&val.to_le_bytes());
            true
        }
        CUDA_R_16F => {
            let Some(off) = idx.checked_mul(2) else {
                return false;
            };
            let Some(dst) = buf.get_mut(off..off + 2) else {
                return false;
            };
            dst.copy_from_slice(&DType::f32_to_f16_bits(val).to_le_bytes());
            true
        }
        CUDA_R_16BF => {
            let Some(off) = idx.checked_mul(2) else {
                return false;
            };
            let Some(dst) = buf.get_mut(off..off + 2) else {
                return false;
            };
            dst.copy_from_slice(&DType::f32_to_bf16_bits(val).to_le_bytes());
            true
        }
        _ => false,
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_mock_cublas_gemm_cm(
    handle: CublasHandle,
    transa: c_int,
    transb: c_int,
    m_cm: c_int,
    n_cm: c_int,
    k_cm: c_int,
    alpha: f32,
    a_ptr: CuDevicePtr,
    a_type: c_int,
    lda: c_int,
    stride_a: i64,
    b_ptr: CuDevicePtr,
    b_type: c_int,
    ldb: c_int,
    stride_b: i64,
    beta: f32,
    c_ptr: CuDevicePtr,
    c_type: c_int,
    ldc: c_int,
    stride_c: i64,
    batch_count: c_int,
    compute_type: c_int,
    algo: c_int,
) -> CublasStatus {
    if handle.is_null()
        || a_ptr == 0
        || b_ptr == 0
        || c_ptr == 0
        || m_cm <= 0
        || n_cm <= 0
        || k_cm <= 0
        || batch_count <= 0
        || stride_a < 0
        || stride_b < 0
        || stride_c < 0
        || (transa != CUBLAS_OP_N && transa != CUBLAS_OP_T)
        || (transb != CUBLAS_OP_N && transb != CUBLAS_OP_T)
    {
        return 7;
    }
    let min_lda = if transa == CUBLAS_OP_N { m_cm } else { k_cm };
    let min_ldb = if transb == CUBLAS_OP_N { k_cm } else { n_cm };
    if lda < min_lda || ldb < min_ldb || ldc < m_cm {
        return 7;
    }
    if compute_type != CUBLAS_COMPUTE_32F && compute_type != CUDA_R_32F {
        return 15;
    }
    if algo != CUBLAS_GEMM_DEFAULT && algo != CUBLAS_GEMM_DEFAULT_TENSOR_OP {
        return 15;
    }
    for dt in [a_type, b_type, c_type] {
        if dt != CUDA_R_32F && dt != CUDA_R_16F && dt != CUDA_R_16BF {
            return 15;
        }
    }
    let (Ok(sa_u), Ok(sb_u), Ok(sc_u)) = (
        usize::try_from(stride_a),
        usize::try_from(stride_b),
        usize::try_from(stride_c),
    ) else {
        return 7;
    };
    let (Some(a_buf), Some(b_buf), Some(mut c_buf)) = (
        read_vram_at(a_ptr),
        read_vram_at(b_ptr),
        read_vram_at(c_ptr),
    ) else {
        return 1;
    };

    let m_u = m_cm as usize;
    let n_u = n_cm as usize;
    let k_u = k_cm as usize;
    let lda_u = lda as usize;
    let ldb_u = ldb as usize;
    let ldc_u = ldc as usize;
    let batch_u = batch_count as usize;

    let ok = (|| -> Option<()> {
        for bi in 0..batch_u {
            let a_base = bi.checked_mul(sa_u)?;
            let b_base = bi.checked_mul(sb_u)?;
            let c_base = bi.checked_mul(sc_u)?;
            for col in 0..n_u {
                for row in 0..m_u {
                    let mut acc = 0.0f32;
                    for p in 0..k_u {
                        let a_rel = if transa == CUBLAS_OP_N {
                            p.checked_mul(lda_u)?.checked_add(row)?
                        } else {
                            row.checked_mul(lda_u)?.checked_add(p)?
                        };
                        let b_rel = if transb == CUBLAS_OP_N {
                            col.checked_mul(ldb_u)?.checked_add(p)?
                        } else {
                            p.checked_mul(ldb_u)?.checked_add(col)?
                        };
                        let av = cublas_load_elem(&a_buf, a_base.checked_add(a_rel)?, a_type)?;
                        let bv = cublas_load_elem(&b_buf, b_base.checked_add(b_rel)?, b_type)?;
                        acc += av * bv;
                    }
                    let c_rel = col.checked_mul(ldc_u)?.checked_add(row)?;
                    let c_idx = c_base.checked_add(c_rel)?;
                    let out_val = if beta == 0.0 {
                        alpha * acc
                    } else {
                        alpha * acc + beta * cublas_load_elem(&c_buf, c_idx, c_type)?
                    };
                    if !cublas_store_elem(&mut c_buf, c_idx, c_type, out_val) {
                        return None;
                    }
                }
            }
        }
        Some(())
    })();
    if ok.is_none() || !write_vram_at(c_ptr, &c_buf) {
        return 7;
    }
    record_mock_launch();
    CUBLAS_STATUS_SUCCESS
}

unsafe extern "system" fn mock_cublas_sgemm(
    handle: CublasHandle,
    transa: CublasOperation,
    transb: CublasOperation,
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
) -> CublasStatus {
    if alpha.is_null() || beta.is_null() {
        return 7;
    }
    // SAFETY: `alpha` and `beta` were checked non-null.
    let (alpha_v, beta_v) = unsafe { (*alpha, *beta) };
    eval_mock_cublas_gemm_cm(
        handle,
        transa,
        transb,
        m_cm,
        n_cm,
        k_cm,
        alpha_v,
        a_cm as usize as u64,
        CUDA_R_32F,
        lda,
        0,
        b_cm as usize as u64,
        CUDA_R_32F,
        ldb,
        0,
        beta_v,
        c_cm as usize as u64,
        CUDA_R_32F,
        ldc,
        0,
        1,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT,
    )
}

unsafe extern "system" fn mock_cublas_sgemm_strided_batched(
    handle: CublasHandle,
    transa: c_int,
    transb: c_int,
    m_cm: c_int,
    n_cm: c_int,
    k_cm: c_int,
    alpha: *const f32,
    a_cm: *const f32,
    lda: c_int,
    stride_a: i64,
    b_cm: *const f32,
    ldb: c_int,
    stride_b: i64,
    beta: *const f32,
    c_cm: *mut f32,
    ldc: c_int,
    stride_c: i64,
    batch_count: c_int,
) -> CublasStatus {
    if alpha.is_null() || beta.is_null() {
        return 7;
    }
    // SAFETY: `alpha` and `beta` were checked non-null.
    let (alpha_v, beta_v) = unsafe { (*alpha, *beta) };
    eval_mock_cublas_gemm_cm(
        handle,
        transa,
        transb,
        m_cm,
        n_cm,
        k_cm,
        alpha_v,
        a_cm as usize as u64,
        CUDA_R_32F,
        lda,
        stride_a,
        b_cm as usize as u64,
        CUDA_R_32F,
        ldb,
        stride_b,
        beta_v,
        c_cm as usize as u64,
        CUDA_R_32F,
        ldc,
        stride_c,
        batch_count,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT,
    )
}

unsafe extern "system" fn mock_cublas_gemm_ex(
    handle: CublasHandle,
    transa: c_int,
    transb: c_int,
    m_cm: c_int,
    n_cm: c_int,
    k_cm: c_int,
    alpha: *const c_void,
    a_cm: *const c_void,
    a_type: c_int,
    lda: c_int,
    b_cm: *const c_void,
    b_type: c_int,
    ldb: c_int,
    beta: *const c_void,
    c_cm: *mut c_void,
    c_type: c_int,
    ldc: c_int,
    compute_type: c_int,
    algo: c_int,
) -> CublasStatus {
    if alpha.is_null() || beta.is_null() {
        return 7;
    }
    if compute_type != CUBLAS_COMPUTE_32F && compute_type != CUDA_R_32F {
        return 15;
    }
    // SAFETY: `alpha` and `beta` are non-null `f32` scale pointers for FP32 compute types.
    let (alpha_v, beta_v) = unsafe { (*(alpha.cast::<f32>()), *(beta.cast::<f32>())) };
    eval_mock_cublas_gemm_cm(
        handle,
        transa,
        transb,
        m_cm,
        n_cm,
        k_cm,
        alpha_v,
        a_cm as usize as u64,
        a_type,
        lda,
        0,
        b_cm as usize as u64,
        b_type,
        ldb,
        0,
        beta_v,
        c_cm as usize as u64,
        c_type,
        ldc,
        0,
        1,
        compute_type,
        algo,
    )
}

unsafe extern "system" fn mock_cublas_gemm_strided_batched_ex(
    handle: CublasHandle,
    transa: c_int,
    transb: c_int,
    m_cm: c_int,
    n_cm: c_int,
    k_cm: c_int,
    alpha: *const c_void,
    a_cm: *const c_void,
    a_type: c_int,
    lda: c_int,
    stride_a: i64,
    b_cm: *const c_void,
    b_type: c_int,
    ldb: c_int,
    stride_b: i64,
    beta: *const c_void,
    c_cm: *mut c_void,
    c_type: c_int,
    ldc: c_int,
    stride_c: i64,
    batch_count: c_int,
    compute_type: c_int,
    algo: c_int,
) -> CublasStatus {
    if alpha.is_null() || beta.is_null() {
        return 7;
    }
    if compute_type != CUBLAS_COMPUTE_32F && compute_type != CUDA_R_32F {
        return 15;
    }
    // SAFETY: `alpha` and `beta` are non-null `f32` scale pointers for FP32 compute types.
    let (alpha_v, beta_v) = unsafe { (*(alpha.cast::<f32>()), *(beta.cast::<f32>())) };
    eval_mock_cublas_gemm_cm(
        handle,
        transa,
        transb,
        m_cm,
        n_cm,
        k_cm,
        alpha_v,
        a_cm as usize as u64,
        a_type,
        lda,
        stride_a,
        b_cm as usize as u64,
        b_type,
        ldb,
        stride_b,
        beta_v,
        c_cm as usize as u64,
        c_type,
        ldc,
        stride_c,
        batch_count,
        compute_type,
        algo,
    )
}

pub(super) fn new_mock_cuda_context(ordinal: usize) -> FireResult<Arc<CudaContext>> {
    let driver = Arc::new(LoadedCudaDriver::from_symbols(CudaRuntimeSymbols {
        cu_init: mock_cu_init,
        cu_driver_get_version: Some(mock_cu_driver_ver),
        cu_device_get_count: mock_cu_device_count,
        cu_device_get: mock_cu_device_get,
        cu_device_get_name: mock_cu_device_name,
        cu_device_total_mem: Some(TotalMemFn::V2(mock_cu_total_mem_v2)),
        cu_ctx_create: mock_cu_ctx_create,
        cu_ctx_destroy: mock_cu_ctx_destroy,
        cu_ctx_set_current: mock_cu_ctx_set_current,
        cu_mem_alloc: mock_cu_mem_alloc,
        cu_mem_free: mock_cu_mem_free,
        cu_memcpy_htod: mock_cu_memcpy_htod,
        cu_memcpy_dtoh: mock_cu_memcpy_dtoh,
        cu_memcpy_dtod: mock_cu_memcpy_dtod,
        cu_memset_d8: mock_cu_memset_d8,
        cu_module_load_data: mock_cu_module_load_data,
        cu_module_unload: mock_cu_module_unload,
        cu_module_get_function: mock_cu_module_get_function,
        cu_launch_kernel: mock_cu_launch_kernel,
        cu_stream_create: mock_cu_stream_create,
        cu_stream_destroy: mock_cu_stream_destroy,
        cu_stream_synchronize: mock_cu_stream_synchronize,
        cu_ctx_synchronize: mock_cu_ctx_synchronize,
    }));
    let nvrtc = NvrtcCompiler::from_symbols(NvrtcSymbols {
        nvrtc_create_program: mock_nvrtc_create,
        nvrtc_compile_program: mock_nvrtc_compile,
        nvrtc_get_ptx_size: mock_nvrtc_ptx_size,
        nvrtc_get_ptx: mock_nvrtc_ptx,
        nvrtc_get_program_log_size: mock_nvrtc_log_size,
        nvrtc_get_program_log: mock_nvrtc_log,
        nvrtc_destroy_program: mock_nvrtc_destroy,
    });
    let cublas = LoadedCublas::from_symbols(CublasSymbols {
        cublas_create: mock_cublas_create,
        cublas_destroy: mock_cublas_destroy,
        cublas_set_stream: Some(mock_cublas_set_stream),
        cublas_set_workspace: None,
        cublas_sgemm: mock_cublas_sgemm,
        cublas_sgemm_strided_batched: Some(mock_cublas_sgemm_strided_batched),
        cublas_gemm_ex: Some(mock_cublas_gemm_ex),
        cublas_gemm_strided_batched_ex: Some(mock_cublas_gemm_strided_batched_ex),
    });
    let cache_dir = std::env::temp_dir().join(format!(
        "fire_mock_cuda_cache_{}_{ordinal}",
        std::process::id()
    ));
    CudaContext::from_parts(ordinal, driver, Some(nvrtc), Some(cublas), Some(cache_dir))
}
