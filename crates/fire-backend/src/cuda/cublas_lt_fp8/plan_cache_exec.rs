//! cuBLASLt FP8 matmul descriptor guards, plan cache, and native Tensor Core execution.

use std::collections::HashMap;
use std::ffi::{c_int, c_void};
use std::mem::size_of;
use std::ptr;

use fire_types::{DType, FireError, FireResult, Shape, Strides};

use crate::cuda::async_rt;
use crate::cuda::driver::{
    cu_check, cublas_check, CuDevicePtr, CuStream, CublasLtHandle, CublasLtMatmulAlgo,
    CublasLtMatmulDesc, CublasLtMatmulHeuristicResult, CublasLtMatmulPreference,
    CublasLtMatrixLayout, CublasLtSymbols, FnCublasLtMatmulDescDestroy,
    FnCublasLtMatmulPreferenceDestroy, FnCublasLtMatrixLayoutDestroy, CUBLASLT_EPILOGUE_BIAS,
    CUBLASLT_EPILOGUE_DEFAULT, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
    CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, CUBLASLT_MATMUL_DESC_BIAS_POINTER,
    CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, CUBLASLT_MATMUL_DESC_EPILOGUE,
    CUBLASLT_MATMUL_DESC_FAST_ACCUM, CUBLASLT_MATMUL_DESC_TRANSA, CUBLASLT_MATMUL_DESC_TRANSB,
    CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, CUBLAS_COMPUTE_32F, CUBLAS_OP_N, CUBLAS_OP_T,
    CUBLAS_STATUS_SUCCESS, CUDA_R_16BF, CUDA_R_16F, CUDA_R_32F, CUDA_R_8F_E4M3, CUDA_R_8F_E5M2,
};
use crate::cuda::{CudaBuffer, CudaContext};
use crate::{StorageBuffer, TensorView};

/// Maximum persistent cuBLAS workspace size exposed to cuBLASLt heuristics (32 MiB).
const MAX_LT_WORKSPACE_BYTES: usize = 32 * 1024 * 1024;

/// Maximum cached [`LtCachedPlan`] entries stored per [`crate::cuda::CublasState`].
const MAX_LT_ALGO_CACHE_ENTRIES: usize = 256;

/// Cache key identifying a cuBLASLt FP8 matmul shape, stride, dtype, epilogue, and workspace cap.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct LtAlgoCacheKey {
    m: u64,
    n: u64,
    k: u64,
    lda: i64,
    ldb: i64,
    a_dt: c_int,
    b_dt: c_int,
    c_dt: c_int,
    out_dt: c_int,
    bias_dt: Option<c_int>,
    fast_accum: bool,
    max_ws_bytes: usize,
}

struct LtMatmulDescGuard {
    raw: CublasLtMatmulDesc,
    destroy: FnCublasLtMatmulDescDestroy,
}

impl LtMatmulDescGuard {
    fn new(lt: &CublasLtSymbols, compute_type: c_int, scale_type: c_int) -> FireResult<Self> {
        let mut raw: CublasLtMatmulDesc = ptr::null_mut();
        // SAFETY: `lt` holds resolved cuBLASLt symbols and `&mut raw` is a valid output slot.
        let st = unsafe { (lt.cublas_lt_matmul_desc_create)(&mut raw, compute_type, scale_type) };
        cublas_check(st, "cublasLtMatmulDescCreate")?;
        if raw.is_null() {
            return Err(FireError::BackendError(
                "cublasLtMatmulDescCreate returned null descriptor".into(),
            ));
        }
        Ok(Self {
            raw,
            destroy: lt.cublas_lt_matmul_desc_destroy,
        })
    }

    fn set_attr<T>(&self, lt: &CublasLtSymbols, attr: c_int, val: &T) -> FireResult<()> {
        // SAFETY: `self.raw` is live and `val` matches the cuBLASLt attribute size and ABI.
        let st = unsafe {
            (lt.cublas_lt_matmul_desc_set_attribute)(
                self.raw,
                attr,
                (val as *const T).cast::<c_void>(),
                size_of::<T>(),
            )
        };
        cublas_check(st, "cublasLtMatmulDescSetAttribute")
    }
}

impl Drop for LtMatmulDescGuard {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: `self.raw` was created by `cublasLtMatmulDescCreate` and is destroyed once.
            unsafe {
                let _ = (self.destroy)(self.raw);
            }
            self.raw = ptr::null_mut();
        }
    }
}

struct LtMatrixLayoutGuard {
    raw: CublasLtMatrixLayout,
    destroy: FnCublasLtMatrixLayoutDestroy,
}

impl LtMatrixLayoutGuard {
    fn new(
        lt: &CublasLtSymbols,
        data_type: c_int,
        rows: u64,
        cols: u64,
        ld: i64,
    ) -> FireResult<Self> {
        let mut raw: CublasLtMatrixLayout = ptr::null_mut();
        // SAFETY: `lt` holds resolved cuBLASLt symbols and `&mut raw` is a valid output slot.
        let st =
            unsafe { (lt.cublas_lt_matrix_layout_create)(&mut raw, data_type, rows, cols, ld) };
        cublas_check(st, "cublasLtMatrixLayoutCreate")?;
        if raw.is_null() {
            return Err(FireError::BackendError(
                "cublasLtMatrixLayoutCreate returned null layout".into(),
            ));
        }
        Ok(Self {
            raw,
            destroy: lt.cublas_lt_matrix_layout_destroy,
        })
    }
}

impl Drop for LtMatrixLayoutGuard {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: `self.raw` was created by `cublasLtMatrixLayoutCreate` and is destroyed once.
            unsafe {
                let _ = (self.destroy)(self.raw);
            }
            self.raw = ptr::null_mut();
        }
    }
}

struct LtMatmulPreferenceGuard {
    raw: CublasLtMatmulPreference,
    destroy: FnCublasLtMatmulPreferenceDestroy,
}

impl LtMatmulPreferenceGuard {
    fn new(lt: &CublasLtSymbols) -> FireResult<Self> {
        let mut raw: CublasLtMatmulPreference = ptr::null_mut();
        // SAFETY: `lt` holds resolved cuBLASLt symbols and `&mut raw` is a valid output slot.
        let st = unsafe { (lt.cublas_lt_matmul_preference_create)(&mut raw) };
        cublas_check(st, "cublasLtMatmulPreferenceCreate")?;
        if raw.is_null() {
            return Err(FireError::BackendError(
                "cublasLtMatmulPreferenceCreate returned null preference".into(),
            ));
        }
        Ok(Self {
            raw,
            destroy: lt.cublas_lt_matmul_preference_destroy,
        })
    }

    fn set_attr<T>(&self, lt: &CublasLtSymbols, attr: c_int, val: &T) -> FireResult<()> {
        // SAFETY: `self.raw` is live and `val` matches the cuBLASLt preference attribute ABI.
        let st = unsafe {
            (lt.cublas_lt_matmul_preference_set_attribute)(
                self.raw,
                attr,
                (val as *const T).cast::<c_void>(),
                size_of::<T>(),
            )
        };
        cublas_check(st, "cublasLtMatmulPreferenceSetAttribute")
    }
}

impl Drop for LtMatmulPreferenceGuard {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: `self.raw` was created by `cublasLtMatmulPreferenceCreate` and is destroyed once.
            unsafe {
                let _ = (self.destroy)(self.raw);
            }
            self.raw = ptr::null_mut();
        }
    }
}

/// Persistent cuBLASLt matrix layouts, matmul descriptor, heuristic algorithm, and required
/// workspace size cached per [`LtAlgoCacheKey`] inside [`crate::cuda::CublasState`].
pub(crate) struct LtCachedPlan {
    a_layout: LtMatrixLayoutGuard,
    b_layout: LtMatrixLayoutGuard,
    c_layout: LtMatrixLayoutGuard,
    d_layout: LtMatrixLayoutGuard,
    desc: LtMatmulDescGuard,
    algo: CublasLtMatmulAlgo,
    ws_needed: usize,
}

// SAFETY: `LtCachedPlan` owns cuBLASLt layout/desc handles accessed exclusively under
// `Mutex<CublasState>` and cleared in `CublasState::drop` before `cublasLtDestroy`.
unsafe impl Send for LtCachedPlan {}

impl LtCachedPlan {
    fn update_dynamic_attrs(
        &self,
        lt: &CublasLtSymbols,
        a_scale_dev_ptr: CuDevicePtr,
        b_scale_dev_ptr: CuDevicePtr,
        bias_dev_ptr: Option<CuDevicePtr>,
    ) -> FireResult<()> {
        let a_scale_ptr: *const c_void = a_scale_dev_ptr as usize as *const c_void;
        let b_scale_ptr: *const c_void = b_scale_dev_ptr as usize as *const c_void;
        self.desc
            .set_attr(lt, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_scale_ptr)?;
        self.desc
            .set_attr(lt, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_scale_ptr)?;
        if let Some(bias_dev_ptr) = bias_dev_ptr {
            let bias_ptr: *const c_void = bias_dev_ptr as usize as *const c_void;
            self.desc
                .set_attr(lt, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_ptr)?;
        }
        Ok(())
    }
}

type LtLayoutQuad = (
    LtMatrixLayoutGuard,
    LtMatrixLayoutGuard,
    LtMatrixLayoutGuard,
    LtMatrixLayoutGuard,
);

fn create_lt_layouts(
    lt: &CublasLtSymbols,
    key: &LtAlgoCacheKey,
    ldc_i64: i64,
) -> Option<LtLayoutQuad> {
    let a = LtMatrixLayoutGuard::new(lt, key.a_dt, key.k, key.n, key.lda).ok()?;
    let b = LtMatrixLayoutGuard::new(lt, key.b_dt, key.k, key.m, key.ldb).ok()?;
    let c = LtMatrixLayoutGuard::new(lt, key.c_dt, key.n, key.m, ldc_i64).ok()?;
    let d = LtMatrixLayoutGuard::new(lt, key.out_dt, key.n, key.m, ldc_i64).ok()?;
    Some((a, b, c, d))
}

#[allow(clippy::too_many_arguments)]
fn build_and_cache_lt_plan(
    cache: &mut HashMap<LtAlgoCacheKey, LtCachedPlan>,
    lt: &CublasLtSymbols,
    lt_handle: CublasLtHandle,
    key: LtAlgoCacheKey,
    ldc_i64: i64,
    a_scale_dev_ptr: CuDevicePtr,
    b_scale_dev_ptr: CuDevicePtr,
    bias_epilogue: Option<(CuDevicePtr, c_int)>,
    ws_bytes: usize,
    pref: &mut Option<LtMatmulPreferenceGuard>,
    pending_layouts: &mut Option<LtLayoutQuad>,
) -> bool {
    let Ok(desc) = build_lt_matmul_desc(
        lt,
        a_scale_dev_ptr,
        b_scale_dev_ptr,
        key.fast_accum,
        bias_epilogue,
    ) else {
        return false;
    };
    let Some(layouts) = pending_layouts
        .take()
        .or_else(|| create_lt_layouts(lt, &key, ldc_i64))
    else {
        return false;
    };
    if let Some(h) = get_or_init_lt_pref(pref, lt, ws_bytes).and_then(|p| {
        query_lt_heuristic(
            lt, lt_handle, &desc, &layouts.0, &layouts.1, &layouts.2, &layouts.3, p, ws_bytes,
        )
    }) {
        let (a_layout, b_layout, c_layout, d_layout) = layouts;
        if cache.len() >= MAX_LT_ALGO_CACHE_ENTRIES && !cache.contains_key(&key) {
            cache.clear();
        }
        cache.insert(
            key,
            LtCachedPlan {
                a_layout,
                b_layout,
                c_layout,
                d_layout,
                desc,
                algo: h.algo,
                ws_needed: h.workspace_size,
            },
        );
        true
    } else {
        *pending_layouts = Some(layouts);
        false
    }
}

#[inline]
fn is_fp8_dtype(dtype: DType) -> bool {
    matches!(dtype, DType::F8E4M3Fn | DType::F8E5M2)
}

#[inline]
fn fp8_cuda_dtype(dtype: DType) -> FireResult<c_int> {
    match dtype {
        DType::F8E4M3Fn => Ok(CUDA_R_8F_E4M3),
        DType::F8E5M2 => Ok(CUDA_R_8F_E5M2),
        other => Err(FireError::DTypeMismatch(format!(
            "scaled_mm requires FP8 inputs (F8E4M3Fn or F8E5M2), got {other}"
        ))),
    }
}

#[inline]
fn out_cuda_dtype(dtype: DType) -> FireResult<c_int> {
    match dtype {
        DType::F32 => Ok(CUDA_R_32F),
        DType::F16 => Ok(CUDA_R_16F),
        DType::BF16 => Ok(CUDA_R_16BF),
        other => Err(FireError::DTypeMismatch(format!(
            "scaled_mm out_dtype must be F32, BF16, or F16, got {other}"
        ))),
    }
}

fn checked_device_ptr_at(
    base: CuDevicePtr,
    elem_offset: usize,
    elem_bytes: usize,
    op: &str,
    label: &str,
) -> FireResult<CuDevicePtr> {
    if base == 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op}: buffer '{label}' has null device pointer"
        )));
    }
    let byte_off = elem_offset
        .checked_mul(elem_bytes)
        .and_then(|b| u64::try_from(b).ok())
        .ok_or_else(|| {
            FireError::OutOfBounds(format!("{op}: byte offset overflows u64 for '{label}'"))
        })?;
    base.checked_add(byte_off).ok_or_else(|| {
        FireError::OutOfBounds(format!("{op}: device pointer overflows u64 for '{label}'"))
    })
}

fn validate_strided_bounds(
    buf: &CudaBuffer,
    view: &TensorView<'_>,
    op: &str,
    label: &str,
) -> FireResult<()> {
    let numel = view.shape.checked_numel()?;
    if numel == 0 {
        return Ok(());
    }
    let dims = view.shape.dims();
    let strides = view.strides.as_slice();
    if dims.len() != strides.len() {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: '{label}' shape rank {} does not match strides len {}",
            dims.len(),
            strides.len()
        )));
    }
    let mut max_elem = view.offset;
    for (&d, &s) in dims.iter().zip(strides.iter()) {
        if d > 1 {
            let span = (d - 1).checked_mul(s).ok_or_else(|| {
                FireError::OutOfBounds(format!("{op}: '{label}' stride span overflow"))
            })?;
            max_elem = max_elem.checked_add(span).ok_or_else(|| {
                FireError::OutOfBounds(format!("{op}: '{label}' max element offset overflow"))
            })?;
        }
    }
    let req_elems = max_elem.checked_add(1).ok_or_else(|| {
        FireError::OutOfBounds(format!("{op}: '{label}' required element count overflow"))
    })?;
    let req_bytes = req_elems
        .checked_mul(view.dtype.byte_size())
        .ok_or_else(|| {
            FireError::OutOfBounds(format!("{op}: '{label}' required byte size overflow"))
        })?;
    if buf.len() < req_bytes {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: buffer '{label}' too small: got {} bytes, need at least {req_bytes} bytes",
            buf.len()
        )));
    }
    if req_bytes > 0 && buf.device_ptr() == 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op}: buffer '{label}' has null device pointer for {req_bytes} required bytes"
        )));
    }
    Ok(())
}

/// Returns `true` iff inputs satisfy Ada/Hopper (`sm_89+`) cuBLASLt FP8 Tensor Core constraints:
/// `cc >= (8, 9)`, non-zero 16-aligned `(M, N, K)`, non-`(E5M2, E5M2)` pair, and 16B-aligned TN
/// layout (`a` row-major, `b` column-major).
#[allow(clippy::too_many_arguments)]
pub(super) fn is_cublas_lt_fp8_eligible(
    cc: (i32, i32),
    m: usize,
    n: usize,
    k: usize,
    a_dtype: DType,
    b_dtype: DType,
    a_ptr: CuDevicePtr,
    a_strides: &[usize],
    b_ptr: CuDevicePtr,
    b_strides: &[usize],
) -> bool {
    if cc < (8, 9) {
        return false;
    }
    if m == 0 || n == 0 || k == 0 {
        return false;
    }
    if !m.is_multiple_of(16) || !n.is_multiple_of(16) || !k.is_multiple_of(16) {
        return false;
    }
    if !is_fp8_dtype(a_dtype) || !is_fp8_dtype(b_dtype) {
        return false;
    }
    if a_dtype == DType::F8E5M2 && b_dtype == DType::F8E5M2 {
        return false;
    }
    if a_strides.len() != 2 || b_strides.len() != 2 {
        return false;
    }
    let a_row_major = a_strides[1] == 1 && a_strides[0] >= k && a_strides[0].is_multiple_of(16);
    let b_col_major = b_strides[0] == 1 && b_strides[1] >= k && b_strides[1].is_multiple_of(16);
    a_row_major && b_col_major && a_ptr.is_multiple_of(16) && b_ptr.is_multiple_of(16)
}

/// Returns the cuBLASLt bias `cudaDataType_t` when `bias` is eligible for `CUBLASLT_EPILOGUE_BIAS`
/// (contiguous 1D, 16-byte aligned device pointer, matching `out_dtype`, and `F16` or `BF16`).
pub(super) fn bias_epilogue_dtype(
    bias: &TensorView<'_>,
    bias_ptr: CuDevicePtr,
    out_dtype: DType,
) -> Option<c_int> {
    if !bias.is_contiguous() || !bias_ptr.is_multiple_of(16) || bias.dtype != out_dtype {
        return None;
    }
    match bias.dtype {
        DType::F16 => Some(CUDA_R_16F),
        DType::BF16 => Some(CUDA_R_16BF),
        _ => None,
    }
}

fn build_lt_matmul_desc(
    lt: &CublasLtSymbols,
    a_scale_dev_ptr: CuDevicePtr,
    b_scale_dev_ptr: CuDevicePtr,
    use_fast_accum: bool,
    bias_epilogue: Option<(CuDevicePtr, c_int)>,
) -> FireResult<LtMatmulDescGuard> {
    let desc = LtMatmulDescGuard::new(lt, CUBLAS_COMPUTE_32F, CUDA_R_32F)?;
    let trans_a: c_int = CUBLAS_OP_T;
    let trans_b: c_int = CUBLAS_OP_N;
    let fast_accum: i8 = i8::from(use_fast_accum);
    let a_scale_ptr: *const c_void = a_scale_dev_ptr as usize as *const c_void;
    let b_scale_ptr: *const c_void = b_scale_dev_ptr as usize as *const c_void;

    desc.set_attr(lt, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a)?;
    desc.set_attr(lt, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b)?;
    desc.set_attr(lt, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_scale_ptr)?;
    desc.set_attr(lt, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_scale_ptr)?;
    desc.set_attr(lt, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum)?;

    if let Some((bias_dev_ptr, bias_cuda_dt)) = bias_epilogue {
        let epilogue: c_int = CUBLASLT_EPILOGUE_BIAS;
        let bias_ptr: *const c_void = bias_dev_ptr as usize as *const c_void;
        desc.set_attr(lt, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue)?;
        desc.set_attr(lt, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_ptr)?;
        desc.set_attr(lt, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bias_cuda_dt)?;
    } else {
        let epilogue: c_int = CUBLASLT_EPILOGUE_DEFAULT;
        desc.set_attr(lt, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue)?;
    }
    Ok(desc)
}

fn get_or_init_lt_pref<'a>(
    slot: &'a mut Option<LtMatmulPreferenceGuard>,
    lt: &CublasLtSymbols,
    ws_bytes: usize,
) -> Option<&'a LtMatmulPreferenceGuard> {
    if slot.is_none() {
        let p = LtMatmulPreferenceGuard::new(lt).ok()?;
        let max_ws_u64 = ws_bytes as u64;
        p.set_attr(lt, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws_u64)
            .ok()?;
        *slot = Some(p);
    }
    slot.as_ref()
}

#[allow(clippy::too_many_arguments)]
fn query_lt_heuristic(
    lt: &CublasLtSymbols,
    lt_handle: CublasLtHandle,
    desc: &LtMatmulDescGuard,
    a_layout: &LtMatrixLayoutGuard,
    b_layout: &LtMatrixLayoutGuard,
    c_layout: &LtMatrixLayoutGuard,
    d_layout: &LtMatrixLayoutGuard,
    pref: &LtMatmulPreferenceGuard,
    max_ws_bytes: usize,
) -> Option<CublasLtMatmulHeuristicResult> {
    let mut result = CublasLtMatmulHeuristicResult::default();
    let mut returned_count: c_int = 0;
    // SAFETY: All cuBLASLt handles and descriptors are live and validated; `&mut result`
    // provides space for the requested single heuristic entry.
    let st = unsafe {
        (lt.cublas_lt_matmul_algo_get_heuristic)(
            lt_handle,
            desc.raw,
            a_layout.raw,
            b_layout.raw,
            c_layout.raw,
            d_layout.raw,
            pref.raw,
            1,
            &mut result,
            &mut returned_count,
        )
    };
    if st == CUBLAS_STATUS_SUCCESS
        && returned_count > 0
        && result.state == CUBLAS_STATUS_SUCCESS
        && result.workspace_size <= max_ws_bytes
    {
        Some(result)
    } else {
        None
    }
}

#[derive(Clone, Copy)]
pub(super) enum ScaleSource<'a> {
    Host(f32, f32),
    Device {
        a_view: TensorView<'a>,
        a_buf: &'a CudaBuffer,
        a_ptr: CuDevicePtr,
        b_view: TensorView<'a>,
        b_buf: &'a CudaBuffer,
        b_ptr: CuDevicePtr,
    },
}

impl CudaContext {
    pub(super) fn require_scaled_mm_cuda_buf<'a>(
        &self,
        view: &TensorView<'a>,
        op: &str,
        label: &str,
    ) -> FireResult<&'a CudaBuffer> {
        let StorageBuffer::Cuda(buf) = view.buf else {
            return Err(FireError::DeviceMismatch(format!(
                "{op}: expected Device::Cuda storage for '{label}', got {}",
                view.buf.device()
            )));
        };
        if !buf.belongs_to_pool(&self.pool) {
            return Err(FireError::DeviceMismatch(format!(
                "{op}: buffer '{label}' (cuda:{}) does not belong to cuda:{}'s pool/context",
                buf.ordinal(),
                self.ordinal
            )));
        }
        Ok(buf)
    }

    fn read_device_f32_scalar(
        &self,
        view: &TensorView<'_>,
        buf: &CudaBuffer,
        op: &str,
        label: &str,
    ) -> FireResult<f32> {
        if view.offset == 0 || self.handle.driver.is_live_library() {
            let ptr = checked_device_ptr_at(buf.device_ptr(), view.offset, 4, op, label)?;
            let bytes = self.pool.read_dtoh(ptr, 4)?;
            Ok(f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
        } else {
            let end_bytes = view
                .offset
                .checked_add(1)
                .and_then(|e| e.checked_mul(4))
                .ok_or_else(|| {
                    FireError::OutOfBounds(format!("{op}: '{label}' offset byte overflow"))
                })?;
            let bytes = self.pool.read_dtoh(buf.device_ptr(), end_bytes)?;
            let start = view.offset * 4;
            Ok(f32::from_le_bytes([
                bytes[start],
                bytes[start + 1],
                bytes[start + 2],
                bytes[start + 3],
            ]))
        }
    }

    fn upload_host_scales(
        &self,
        scale_buf: CuDevicePtr,
        scale_a: f32,
        scale_b: f32,
        launch_stream: CuStream,
        is_capturing: bool,
    ) -> FireResult<()> {
        let mut bytes = [0u8; 32];
        // Column-major swap: MatA = b -> scale_b at +0; MatB = a -> scale_a at +16.
        bytes[0..4].copy_from_slice(&scale_b.to_le_bytes());
        bytes[16..20].copy_from_slice(&scale_a.to_le_bytes());

        if let Some(htod_async) = self.handle.driver.async_symbols.cu_memcpy_htod_async {
            // SAFETY: Context is bound, `scale_buf` is a live 32-byte allocation on this context,
            // `launch_stream` is live, and CUDA Driver stages small pageable HtoD transfers before
            // returning (caller guarantees `!is_capturing` for host scales).
            let res = unsafe {
                htod_async(
                    scale_buf,
                    bytes.as_ptr().cast::<c_void>(),
                    bytes.len(),
                    launch_stream,
                )
            };
            cu_check(res, "cuMemcpyHtoDAsync_v2")
        } else {
            if !is_capturing && !launch_stream.is_null() {
                // SAFETY: Context is bound and `launch_stream` is live.
                let sync_res =
                    unsafe { (self.handle.driver.symbols.cu_stream_synchronize)(launch_stream) };
                cu_check(sync_res, "cuStreamSynchronize")?;
            }
            // SAFETY: Context is bound and `scale_buf` has 32 writable device bytes.
            let res = unsafe {
                (self.handle.driver.symbols.cu_memcpy_htod)(
                    scale_buf,
                    bytes.as_ptr().cast::<c_void>(),
                    bytes.len(),
                )
            };
            cu_check(res, "cuMemcpyHtoD_v2")?;
            if !is_capturing && !self.handle.context.is_null() {
                // SAFETY: Context is bound; drain stream-0 HtoD before stream launch.
                let ctx_res = unsafe { (self.handle.driver.symbols.cu_ctx_synchronize)() };
                cu_check(ctx_res, "cuCtxSynchronize")?;
            }
            Ok(())
        }
    }

    /// Executes 2D FP8 scaled GEMM `((a * scale_a) @ (b * scale_b)) + bias` natively on CUDA
    /// using Ada/Hopper (`sm_89+`) cuBLASLt FP8 Tensor Cores when eligible and zero-CPU-fallback
    /// on-device FP16 cuBLAS or NVRTC kernels otherwise.
    #[allow(clippy::too_many_arguments)]
    pub fn run_scaled_mm(
        &self,
        a: TensorView<'_>,
        b: TensorView<'_>,
        scale_a: f32,
        scale_b: f32,
        bias: Option<TensorView<'_>>,
        out_dtype: DType,
        use_fast_accum: bool,
    ) -> FireResult<CudaBuffer> {
        self.run_scaled_mm_impl(
            a,
            b,
            ScaleSource::Host(scale_a, scale_b),
            bias,
            out_dtype,
            use_fast_accum,
            "CudaContext::run_scaled_mm",
        )
    }

    /// Executes 2D FP8 scaled GEMM with device-resident scalar `F32` scale tensors (`scale_a`,
    /// `scale_b`), passing scale pointers directly to cuBLASLt (`A_SCALE_POINTER` /
    /// `B_SCALE_POINTER`) with zero `DtoH` synchronization on the fast path and on-device
    /// multiplication in the FP16 cuBLAS fallback.
    #[allow(clippy::too_many_arguments)]
    pub fn run_scaled_mm_device_scales(
        &self,
        a: TensorView<'_>,
        b: TensorView<'_>,
        scale_a: TensorView<'_>,
        scale_b: TensorView<'_>,
        bias: Option<TensorView<'_>>,
        out_dtype: DType,
        use_fast_accum: bool,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_scaled_mm_device_scales";
        if scale_a.dtype != DType::F32 || scale_b.dtype != DType::F32 {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: scale_a and scale_b must have dtype F32, got {} and {}",
                scale_a.dtype, scale_b.dtype
            )));
        }
        if scale_a.shape.checked_numel()? != 1 || scale_b.shape.checked_numel()? != 1 {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: scale_a and scale_b must be 1-element scalar tensors, got {} and {}",
                scale_a.shape, scale_b.shape
            )));
        }
        let sa_buf = self.require_scaled_mm_cuda_buf(&scale_a, OP, "scale_a")?;
        let sb_buf = self.require_scaled_mm_cuda_buf(&scale_b, OP, "scale_b")?;
        validate_strided_bounds(sa_buf, &scale_a, OP, "scale_a")?;
        validate_strided_bounds(sb_buf, &scale_b, OP, "scale_b")?;
        let sa_ptr = checked_device_ptr_at(sa_buf.device_ptr(), scale_a.offset, 4, OP, "scale_a")?;
        let sb_ptr = checked_device_ptr_at(sb_buf.device_ptr(), scale_b.offset, 4, OP, "scale_b")?;

        self.run_scaled_mm_impl(
            a,
            b,
            ScaleSource::Device {
                a_view: scale_a,
                a_buf: sa_buf,
                a_ptr: sa_ptr,
                b_view: scale_b,
                b_buf: sb_buf,
                b_ptr: sb_ptr,
            },
            bias,
            out_dtype,
            use_fast_accum,
            OP,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_scaled_mm_impl(
        &self,
        a: TensorView<'_>,
        b: TensorView<'_>,
        scales: ScaleSource<'_>,
        bias: Option<TensorView<'_>>,
        out_dtype: DType,
        use_fast_accum: bool,
        op: &str,
    ) -> FireResult<CudaBuffer> {
        if a.shape.rank() != 2 || b.shape.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: requires 2D inputs, got {} and {}",
                a.shape, b.shape
            )));
        }
        let m = a.shape.dims()[0];
        let k_a = a.shape.dims()[1];
        let k_b = b.shape.dims()[0];
        let n = b.shape.dims()[1];
        if k_a != k_b {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: inner dimension mismatch: {} vs {}",
                a.shape, b.shape
            )));
        }
        let k = k_a;

        if !is_fp8_dtype(a.dtype) || !is_fp8_dtype(b.dtype) {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: requires FP8 inputs (F8E4M3Fn or F8E5M2), got {} and {}",
                a.dtype, b.dtype
            )));
        }
        let _ = out_cuda_dtype(out_dtype)?;

        let a_buf = self.require_scaled_mm_cuda_buf(&a, op, "a")?;
        let b_buf = self.require_scaled_mm_cuda_buf(&b, op, "b")?;
        validate_strided_bounds(a_buf, &a, op, "a")?;
        validate_strided_bounds(b_buf, &b, op, "b")?;

        if let Some(bv) = bias {
            if bv.shape.rank() != 1 || bv.shape.dims()[0] != n {
                return Err(FireError::ShapeMismatch(format!(
                    "{op}: bias must have shape [{n}], got {}",
                    bv.shape
                )));
            }
            if !bv.dtype.is_floating_point() {
                return Err(FireError::DTypeMismatch(format!(
                    "{op}: bias must have a floating-point dtype, got {}",
                    bv.dtype
                )));
            }
            let bias_buf = self.require_scaled_mm_cuda_buf(&bv, op, "bias")?;
            validate_strided_bounds(bias_buf, &bv, op, "bias")?;
        }

        let out_numel = m
            .checked_mul(n)
            .ok_or_else(|| FireError::InvalidArgument(format!("{op}: output numel overflow")))?;
        let _ = out_numel
            .checked_mul(out_dtype.byte_size())
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: output byte size overflow")))?;

        if out_numel == 0 {
            return self.pool.alloc_zeroed(0);
        }

        match scales {
            ScaleSource::Host(sa, sb)
                if k == 0
                    || !sa.is_finite()
                    || !sb.is_finite()
                    || !(sa * sb).is_finite()
                    || !self.has_cublas() =>
            {
                return self.launch_fire_cuda_scaled_mm(
                    a, a_buf, b, b_buf, sa, sb, bias, out_dtype, m, k, n, op,
                );
            }
            ScaleSource::Device {
                a_view,
                a_buf: sa_buf,
                b_view,
                b_buf: sb_buf,
                ..
            } if k == 0 || !self.has_cublas() => {
                if k == 0 {
                    let f32_bytes = out_numel.checked_mul(4).ok_or_else(|| {
                        FireError::OutOfBounds(format!("{op}: f32 scratch byte size overflow"))
                    })?;
                    let zeros_f32 = self.pool.alloc_zeroed(f32_bytes)?;
                    let mut c_f32 =
                        self.scale_f32_by_device_scales(zeros_f32, a_view, b_view, m, n)?;
                    if let Some(bv) = bias {
                        c_f32 = self.add_bias_f32(c_f32, bv, m, n)?;
                    }
                    return self.cast_f32_to_out_dtype(c_f32, m, n, out_dtype);
                }
                let sa = self.read_device_f32_scalar(&a_view, sa_buf, op, "scale_a")?;
                let sb = self.read_device_f32_scalar(&b_view, sb_buf, op, "scale_b")?;
                return self.launch_fire_cuda_scaled_mm(
                    a, a_buf, b, b_buf, sa, sb, bias, out_dtype, m, k, n, op,
                );
            }
            _ => {}
        }

        if let Some((out_buf, fused_bias)) = self.try_cublas_lt_fp8_matmul(
            a,
            a_buf,
            b,
            b_buf,
            &scales,
            bias,
            out_dtype,
            use_fast_accum,
            m,
            k,
            n,
            op,
        )? {
            if let Some(bv) = bias {
                if !fused_bias {
                    return self.add_bias_post_gemm(out_buf, bv, m, n, out_dtype);
                }
            }
            return Ok(out_buf);
        }

        if out_dtype == DType::F32 {
            if let Some((bf16_buf, _)) = self.try_cublas_lt_fp8_matmul(
                a,
                a_buf,
                b,
                b_buf,
                &scales,
                None,
                DType::BF16,
                use_fast_accum,
                m,
                k,
                n,
                op,
            )? {
                let sh = Shape::new(&[m, n]);
                let st = Strides::contiguous(&sh);
                let sb = StorageBuffer::Cuda(bf16_buf);
                let view = TensorView {
                    buf: &sb,
                    shape: &sh,
                    strides: &st,
                    offset: 0,
                    dtype: DType::BF16,
                };
                let f32_buf = self.run_cast_dtype(view, DType::F32)?;
                return match bias {
                    Some(bv) => self.add_bias_f32(f32_buf, bv, m, n),
                    None => Ok(f32_buf),
                };
            }
        }

        self.run_scaled_mm_f16_cublas_fallback(a, b, &scales, bias, out_dtype, m, k, n, op)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_cublas_lt_fp8_matmul(
        &self,
        a: TensorView<'_>,
        a_buf: &CudaBuffer,
        b: TensorView<'_>,
        b_buf: &CudaBuffer,
        scales: &ScaleSource<'_>,
        bias: Option<TensorView<'_>>,
        out_dtype: DType,
        use_fast_accum: bool,
        m: usize,
        k: usize,
        n: usize,
        op: &str,
    ) -> FireResult<Option<(CudaBuffer, bool)>> {
        if !self.has_cublas_lt {
            return Ok(None);
        }
        let Some(cublas_mutex) = &self.cublas else {
            return Ok(None);
        };
        let cur = async_rt::current_cuda_stream(self.ordinal);
        let is_capturing = cur.is_capturing();
        if is_capturing && matches!(scales, ScaleSource::Host(..)) {
            return Ok(None);
        }
        let a_ptr = checked_device_ptr_at(a_buf.device_ptr(), a.offset, 1, op, "a")?;
        let b_ptr = checked_device_ptr_at(b_buf.device_ptr(), b.offset, 1, op, "b")?;
        let a_s = a.strides.as_slice();
        let b_s = b.strides.as_slice();
        if !is_cublas_lt_fp8_eligible(
            self.compute_capability,
            m,
            n,
            k,
            a.dtype,
            b.dtype,
            a_ptr,
            a_s,
            b_ptr,
            b_s,
        ) {
            return Ok(None);
        }

        let bias_epilogue = if let Some(bv) = bias {
            let bbuf = self.require_scaled_mm_cuda_buf(&bv, op, "bias")?;
            let bias_ptr = checked_device_ptr_at(
                bbuf.device_ptr(),
                bv.offset,
                bv.dtype.byte_size(),
                op,
                "bias",
            )?;
            bias_epilogue_dtype(&bv, bias_ptr, out_dtype).map(|dt| (bias_ptr, dt))
        } else {
            None
        };

        let a_cuda_dt = fp8_cuda_dtype(b.dtype)?;
        let b_cuda_dt = fp8_cuda_dtype(a.dtype)?;
        let out_cuda_dt = out_cuda_dtype(out_dtype)?;

        let (Ok(m_u64), Ok(n_u64), Ok(k_u64), Ok(lda_i64), Ok(ldb_i64), Ok(ldc_i64)) = (
            u64::try_from(m),
            u64::try_from(n),
            u64::try_from(k),
            i64::try_from(b_s[1]),
            i64::try_from(a_s[0]),
            i64::try_from(n),
        ) else {
            return Ok(None);
        };

        // Allocate output buffer before acquiring `stream -> cublas` locks to preserve lock order.
        let out_bytes = m
            .checked_mul(n)
            .and_then(|v| v.checked_mul(out_dtype.byte_size()))
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: output byte size overflow")))?;
        let out = self.pool.alloc_uninit(out_bytes)?;
        let out_ptr = out.device_ptr();
        if out_ptr == 0 || !out_ptr.is_multiple_of(16) {
            return Ok(None);
        }

        let stream_guard = self.handle.stream.lock().unwrap_or_else(|e| e.into_inner());
        let mut state = cublas_mutex.lock().unwrap_or_else(|e| e.into_inner());
        let (Some(lt), Some(lt_handle)) = (state.lib.lt_symbols, state.lt_handle) else {
            return Ok(None);
        };
        if lt_handle.is_null() {
            return Ok(None);
        }

        self.handle.bind_context()?;

        let cur_raw = cur.raw_handle();
        let is_default = cur.is_default() || cur_raw.is_null();
        let launch_stream = if is_default { *stream_guard } else { cur_raw };

        let (a_scale_dev_ptr, b_scale_dev_ptr, pending_host_scales) = match *scales {
            ScaleSource::Device {
                a_ptr: sa_ptr,
                b_ptr: sb_ptr,
                ..
            } => (sb_ptr, sa_ptr, None),
            ScaleSource::Host(sa, sb) => {
                let Some(scale_buf) = state.lt_scale_buf.filter(|&p| p != 0) else {
                    return Ok(None);
                };
                let Some(scale_a_ptr) = scale_buf.checked_add(16) else {
                    return Ok(None);
                };
                (scale_buf, scale_a_ptr, Some((scale_buf, sa, sb)))
            }
        };

        let (ws_ptr, ws_bytes) = match state.workspace {
            Some((p, len)) if p != 0 && len > 0 => (p, len.min(MAX_LT_WORKSPACE_BYTES)),
            _ => (0u64, 0usize),
        };

        // Map row-major D[M,N] = a[M,K] @ b[K,N] to col-major D_col[N,M] = b^T @ a^T:
        // MatA = b (K x N, ld = b_s1, OP_T), MatB = a (K x M, ld = a_s0, OP_N), MatC/D = out (N x M, ld = N).
        // CUDA 13.x supports C=F32, D=F32 natively; CUDA 12.x requires C=BF16, D=F32 with C=NULL.
        let c_candidates: &[c_int] = if out_dtype == DType::F32 {
            &[CUDA_R_32F, CUDA_R_16BF]
        } else {
            std::slice::from_ref(&out_cuda_dt)
        };
        let make_key = |c_dt: c_int, bias_dt: Option<c_int>| LtAlgoCacheKey {
            m: m_u64,
            n: n_u64,
            k: k_u64,
            lda: lda_i64,
            ldb: ldb_i64,
            a_dt: a_cuda_dt,
            b_dt: b_cuda_dt,
            c_dt,
            out_dt: out_cuda_dt,
            bias_dt,
            fast_accum: use_fast_accum,
            max_ws_bytes: ws_bytes,
        };

        let mut chosen: Option<(LtAlgoCacheKey, bool)> = None;
        let mut skip_bias = false;
        let try_cached = |cache: &mut HashMap<LtAlgoCacheKey, LtCachedPlan>,
                          key: LtAlgoCacheKey,
                          bias_ptr: Option<CuDevicePtr>|
         -> Option<bool> {
            let ok = cache
                .get(&key)
                .filter(|p| p.ws_needed <= ws_bytes)
                .map(|p| {
                    p.update_dynamic_attrs(&lt, a_scale_dev_ptr, b_scale_dev_ptr, bias_ptr)
                        .is_ok()
                })?;
            if !ok {
                cache.remove(&key);
            }
            Some(ok)
        };
        if let Some((b_ptr_val, bdt)) = bias_epilogue {
            for &c_dt in c_candidates {
                let kb = make_key(c_dt, Some(bdt));
                if let Some(ok) = try_cached(&mut state.lt_algo_cache, kb, Some(b_ptr_val)) {
                    if ok {
                        chosen = Some((kb, true));
                        break;
                    }
                    skip_bias = true;
                }
            }
        }
        if chosen.is_none() && (bias_epilogue.is_none() || skip_bias) {
            for &c_dt in c_candidates {
                let kp = make_key(c_dt, None);
                if try_cached(&mut state.lt_algo_cache, kp, None) == Some(true) {
                    chosen = Some((kp, false));
                    break;
                }
            }
        }

        if chosen.is_none() {
            let mut pref: Option<LtMatmulPreferenceGuard> = None;
            for &c_dt in c_candidates {
                let mut pending_layouts: Option<LtLayoutQuad> = None;
                if !skip_bias {
                    if let Some((_, bdt)) = bias_epilogue {
                        let kb = make_key(c_dt, Some(bdt));
                        if build_and_cache_lt_plan(
                            &mut state.lt_algo_cache,
                            &lt,
                            lt_handle,
                            kb,
                            ldc_i64,
                            a_scale_dev_ptr,
                            b_scale_dev_ptr,
                            bias_epilogue,
                            ws_bytes,
                            &mut pref,
                            &mut pending_layouts,
                        ) {
                            chosen = Some((kb, true));
                            break;
                        }
                    }
                }
                let kp = make_key(c_dt, None);
                if try_cached(&mut state.lt_algo_cache, kp, None) == Some(true)
                    || build_and_cache_lt_plan(
                        &mut state.lt_algo_cache,
                        &lt,
                        lt_handle,
                        kp,
                        ldc_i64,
                        a_scale_dev_ptr,
                        b_scale_dev_ptr,
                        None,
                        ws_bytes,
                        &mut pref,
                        &mut pending_layouts,
                    )
                {
                    chosen = Some((kp, false));
                    break;
                }
            }
        }

        let Some((plan_key, fused_bias)) = chosen else {
            return Ok(None);
        };

        if !is_default && !is_capturing && !stream_guard.is_null() {
            // Drain default stream before reusing shared persistent `workspace` / `lt_scale_buf`
            // on a non-blocking user stream.
            // SAFETY: Context is bound and `*stream_guard` is owned by `self.handle`.
            let sync_res =
                unsafe { (self.handle.driver.symbols.cu_stream_synchronize)(*stream_guard) };
            cu_check(sync_res, "cuStreamSynchronize")?;
            state.default_stream_pending = false;
        }

        if let Some((scale_buf, sa, sb)) = pending_host_scales {
            self.upload_host_scales(scale_buf, sa, sb, launch_stream, is_capturing)?;
            if is_default && !is_capturing {
                state.default_stream_pending = true;
            }
        }

        let Some(plan) = state.lt_algo_cache.get(&plan_key) else {
            return Ok(None);
        };

        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;
        let (ws_void, matmul_ws_bytes) = if plan.ws_needed > 0 && ws_ptr != 0 {
            (ws_ptr as usize as *mut c_void, plan.ws_needed)
        } else {
            (ptr::null_mut(), 0)
        };
        let c_void = if plan_key.c_dt != plan_key.out_dt {
            ptr::null()
        } else {
            out_ptr as usize as *const c_void
        };

        // SAFETY: All cuBLASLt handles, descriptors, device pointers, workspace, and stream are
        // validated on the currently bound CUDA context.
        let status = unsafe {
            (lt.cublas_lt_matmul)(
                lt_handle,
                plan.desc.raw,
                (&alpha as *const f32).cast::<c_void>(),
                b_ptr as usize as *const c_void,
                plan.a_layout.raw,
                a_ptr as usize as *const c_void,
                plan.b_layout.raw,
                (&beta as *const f32).cast::<c_void>(),
                c_void,
                plan.c_layout.raw,
                out_ptr as usize as *mut c_void,
                plan.d_layout.raw,
                &plan.algo,
                ws_void,
                matmul_ws_bytes,
                launch_stream,
            )
        };

        if !is_capturing && !is_default {
            // SAFETY: Non-default user stream synchronizes before releasing persistent buffers,
            // even when `cublasLtMatmul` fails after uploading host scales.
            let post_sync =
                unsafe { (self.handle.driver.symbols.cu_stream_synchronize)(launch_stream) };
            cu_check(post_sync, "cuStreamSynchronize")?;
        } else if !is_capturing && is_default && status == CUBLAS_STATUS_SUCCESS {
            state.default_stream_pending = true;
        }

        if status != CUBLAS_STATUS_SUCCESS {
            return Ok(None);
        }

        Ok(Some((out, fused_bias)))
    }
}
