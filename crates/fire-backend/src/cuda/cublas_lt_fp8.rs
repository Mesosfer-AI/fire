//! Native CUDA FP8 `scaled_mm` execution via Ada/Hopper (`sm_89+`) cuBLASLt Tensor Cores
//! with zero-CPU-fallback on-device FP16 cuBLAS and NVRTC kernel fallbacks.

use std::collections::HashMap;
use std::ffi::{c_int, c_void};
use std::mem::size_of;
use std::ptr;

use fire_types::{DType, FireError, FireResult, Shape, Strides};

use super::async_rt;
use super::cublas::CublasGemmParams;
use super::driver::{
    cu_check, cublas_check, CuDevicePtr, CuStream, CublasLtHandle, CublasLtMatmulDesc,
    CublasLtMatmulHeuristicResult, CublasLtMatmulPreference, CublasLtMatrixLayout, CublasLtSymbols,
    FnCublasLtMatmulDescDestroy, FnCublasLtMatmulPreferenceDestroy, FnCublasLtMatrixLayoutDestroy,
    CUBLASLT_EPILOGUE_BIAS, CUBLASLT_EPILOGUE_DEFAULT, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
    CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, CUBLASLT_MATMUL_DESC_BIAS_POINTER,
    CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, CUBLASLT_MATMUL_DESC_EPILOGUE,
    CUBLASLT_MATMUL_DESC_FAST_ACCUM, CUBLASLT_MATMUL_DESC_TRANSA, CUBLASLT_MATMUL_DESC_TRANSB,
    CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, CUBLAS_COMPUTE_32F, CUBLAS_OP_N, CUBLAS_OP_T,
    CUBLAS_STATUS_SUCCESS, CUDA_R_16BF, CUDA_R_16F, CUDA_R_32F, CUDA_R_8F_E4M3, CUDA_R_8F_E5M2,
};
use super::kernels::{cuda_float_dtype_code, CUDA_SCALED_MM_SRC};
use super::{CudaBuffer, CudaContext};
use crate::{BinaryOp, StorageBuffer, TensorView};

/// Maximum persistent cuBLAS workspace size exposed to cuBLASLt heuristics (32 MiB).
const MAX_LT_WORKSPACE_BYTES: usize = 32 * 1024 * 1024;

/// Maximum cached [`LtCachedPlan`] entries stored per [`super::CublasState`].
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
    out_dt: c_int,
    bias_dt: Option<c_int>,
    fast_accum: bool,
    max_ws_bytes: usize,
}

/// 2D thread-block tile size matching `fire_cuda_scaled_mm`.
const TILE_2D: u32 = 16;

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
/// workspace size cached per [`LtAlgoCacheKey`] inside [`super::CublasState`].
pub(crate) struct LtCachedPlan {
    a_layout: LtMatrixLayoutGuard,
    b_layout: LtMatrixLayoutGuard,
    c_layout: LtMatrixLayoutGuard,
    d_layout: LtMatrixLayoutGuard,
    desc: LtMatmulDescGuard,
    algo: super::driver::CublasLtMatmulAlgo,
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
    c_cuda_dt: c_int,
    ldc_i64: i64,
) -> Option<LtLayoutQuad> {
    let a = LtMatrixLayoutGuard::new(lt, key.a_dt, key.k, key.n, key.lda).ok()?;
    let b = LtMatrixLayoutGuard::new(lt, key.b_dt, key.k, key.m, key.ldb).ok()?;
    let c = LtMatrixLayoutGuard::new(lt, c_cuda_dt, key.n, key.m, ldc_i64).ok()?;
    let d = LtMatrixLayoutGuard::new(lt, key.out_dt, key.n, key.m, ldc_i64).ok()?;
    Some((a, b, c, d))
}

enum PlanResolve {
    Ready,
    Miss,
}

#[allow(clippy::too_many_arguments)]
fn resolve_lt_plan(
    cache: &mut HashMap<LtAlgoCacheKey, LtCachedPlan>,
    lt: &CublasLtSymbols,
    lt_handle: CublasLtHandle,
    key: LtAlgoCacheKey,
    c_cuda_dt: c_int,
    ldc_i64: i64,
    a_scale_dev_ptr: CuDevicePtr,
    b_scale_dev_ptr: CuDevicePtr,
    bias_epilogue: Option<(CuDevicePtr, c_int)>,
    ws_bytes: usize,
    pref: &mut Option<LtMatmulPreferenceGuard>,
    pending_layouts: &mut Option<LtLayoutQuad>,
) -> PlanResolve {
    if let Some(updated) = cache
        .get(&key)
        .filter(|p| p.ws_needed <= ws_bytes)
        .map(|plan| {
            plan.update_dynamic_attrs(
                lt,
                a_scale_dev_ptr,
                b_scale_dev_ptr,
                bias_epilogue.map(|(ptr, _)| ptr),
            )
            .is_ok()
        })
    {
        if updated {
            return PlanResolve::Ready;
        }
        cache.remove(&key);
        return PlanResolve::Miss;
    }
    let Ok(desc) = build_lt_matmul_desc(
        lt,
        a_scale_dev_ptr,
        b_scale_dev_ptr,
        key.fast_accum,
        bias_epilogue,
    ) else {
        return PlanResolve::Miss;
    };
    let Some(layouts) = pending_layouts
        .take()
        .or_else(|| create_lt_layouts(lt, &key, c_cuda_dt, ldc_i64))
    else {
        return PlanResolve::Miss;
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
        PlanResolve::Ready
    } else {
        *pending_layouts = Some(layouts);
        PlanResolve::Miss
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
fn is_cublas_lt_fp8_eligible(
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
fn bias_epilogue_dtype(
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
enum ScaleSource<'a> {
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
    fn require_scaled_mm_cuda_buf<'a>(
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

        self.run_scaled_mm_f16_cublas_fallback(a, b, &scales, bias, out_dtype, m, k, n, op)
    }

    #[allow(clippy::too_many_arguments)]
    fn try_cublas_lt_fp8_matmul(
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
        // CUDA 12.x FP8 cublasLt with D=F32 requires C=BF16 (or F16) and C=NULL when beta == 0.
        let c_cuda_dt = if out_dtype == DType::F32 {
            CUDA_R_16BF
        } else {
            out_cuda_dt
        };

        let make_key = |bias_dt: Option<c_int>| LtAlgoCacheKey {
            m: m_u64,
            n: n_u64,
            k: k_u64,
            lda: lda_i64,
            ldb: ldb_i64,
            a_dt: a_cuda_dt,
            b_dt: b_cuda_dt,
            out_dt: out_cuda_dt,
            bias_dt,
            fast_accum: use_fast_accum,
            max_ws_bytes: ws_bytes,
        };
        let key_bias = bias_epilogue.map(|(_, bdt)| make_key(Some(bdt)));
        let key_plain = make_key(None);

        let mut pref: Option<LtMatmulPreferenceGuard> = None;
        let mut pending_layouts: Option<LtLayoutQuad> = None;
        let mut chosen: Option<(LtAlgoCacheKey, bool)> = None;

        if let Some(key) = key_bias {
            if matches!(
                resolve_lt_plan(
                    &mut state.lt_algo_cache,
                    &lt,
                    lt_handle,
                    key,
                    c_cuda_dt,
                    ldc_i64,
                    a_scale_dev_ptr,
                    b_scale_dev_ptr,
                    bias_epilogue,
                    ws_bytes,
                    &mut pref,
                    &mut pending_layouts,
                ),
                PlanResolve::Ready
            ) {
                chosen = Some((key, true));
            }
        }

        if chosen.is_none() {
            match resolve_lt_plan(
                &mut state.lt_algo_cache,
                &lt,
                lt_handle,
                key_plain,
                c_cuda_dt,
                ldc_i64,
                a_scale_dev_ptr,
                b_scale_dev_ptr,
                None,
                ws_bytes,
                &mut pref,
                &mut pending_layouts,
            ) {
                PlanResolve::Ready => chosen = Some((key_plain, false)),
                PlanResolve::Miss => return Ok(None),
            }
        }

        drop(pending_layouts);
        drop(pref);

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
        let c_void = if out_dtype == DType::F32 {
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

    #[allow(clippy::too_many_arguments)]
    fn run_scaled_mm_f16_cublas_fallback(
        &self,
        a: TensorView<'_>,
        b: TensorView<'_>,
        scales: &ScaleSource<'_>,
        bias: Option<TensorView<'_>>,
        out_dtype: DType,
        m: usize,
        k: usize,
        n: usize,
        op: &str,
    ) -> FireResult<CudaBuffer> {
        let a_f16 = self.run_cast_dtype(a, DType::F16)?;

        let b_s = b.strides.as_slice();
        let (b_f16, trans_b, ldb) = if b_s[0] == 1 && b_s[1] == k && k > 1 {
            // Column-major contiguous `b` is a row-major `[N, K]` buffer; cast contiguously.
            let bt_shape = Shape::new(&[n, k]);
            let bt_strides = Strides::new(&[k, 1]);
            let bt_view = TensorView {
                buf: b.buf,
                shape: &bt_shape,
                strides: &bt_strides,
                offset: b.offset,
                dtype: b.dtype,
            };
            (self.run_cast_dtype(bt_view, DType::F16)?, true, k)
        } else {
            (self.run_cast_dtype(b, DType::F16)?, false, n)
        };

        let out_numel = m
            .checked_mul(n)
            .ok_or_else(|| FireError::InvalidArgument(format!("{op}: output numel overflow")))?;

        match *scales {
            ScaleSource::Host(sa, sb) => {
                let alpha = sa * sb;
                let direct_out = bias.is_none() && matches!(out_dtype, DType::F32 | DType::F16);
                let c_dtype = if direct_out { out_dtype } else { DType::F32 };
                let c_bytes = out_numel
                    .checked_mul(c_dtype.byte_size())
                    .ok_or_else(|| FireError::OutOfBounds(format!("{op}: C byte size overflow")))?;
                let mut c_buf = self.pool.alloc_uninit(c_bytes)?;
                self.cublas_gemm_row_major_mixed_c(
                    &a_f16,
                    &b_f16,
                    &mut c_buf,
                    CublasGemmParams {
                        batch_count: 1,
                        m,
                        n,
                        k,
                        a_offset: 0,
                        b_offset: 0,
                        c_offset: 0,
                        trans_a: false,
                        trans_b,
                        lda: k,
                        ldb,
                        ldc: n,
                        stride_a: 0,
                        stride_b: 0,
                        stride_c: 0,
                        alpha,
                        beta: 0.0,
                        dtype: DType::F16,
                    },
                    c_dtype,
                )?;
                if direct_out {
                    return Ok(c_buf);
                }
                let c_f32 = match bias {
                    Some(bv) => self.add_bias_f32(c_buf, bv, m, n)?,
                    None => c_buf,
                };
                self.cast_f32_to_out_dtype(c_f32, m, n, out_dtype)
            }
            ScaleSource::Device { a_view, b_view, .. } => {
                let c_bytes = out_numel
                    .checked_mul(4)
                    .ok_or_else(|| FireError::OutOfBounds(format!("{op}: C byte size overflow")))?;
                let mut c_f32 = self.pool.alloc_uninit(c_bytes)?;
                self.cublas_gemm_row_major_mixed_c(
                    &a_f16,
                    &b_f16,
                    &mut c_f32,
                    CublasGemmParams {
                        batch_count: 1,
                        m,
                        n,
                        k,
                        a_offset: 0,
                        b_offset: 0,
                        c_offset: 0,
                        trans_a: false,
                        trans_b,
                        lda: k,
                        ldb,
                        ldc: n,
                        stride_a: 0,
                        stride_b: 0,
                        stride_c: 0,
                        alpha: 1.0,
                        beta: 0.0,
                        dtype: DType::F16,
                    },
                    DType::F32,
                )?;
                let mut scaled_f32 =
                    self.scale_f32_by_device_scales(c_f32, a_view, b_view, m, n)?;
                if let Some(bv) = bias {
                    scaled_f32 = self.add_bias_f32(scaled_f32, bv, m, n)?;
                }
                self.cast_f32_to_out_dtype(scaled_f32, m, n, out_dtype)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_fire_cuda_scaled_mm(
        &self,
        a: TensorView<'_>,
        a_buf: &CudaBuffer,
        b: TensorView<'_>,
        b_buf: &CudaBuffer,
        scale_a: f32,
        scale_b: f32,
        bias: Option<TensorView<'_>>,
        out_dtype: DType,
        m: usize,
        k: usize,
        n: usize,
        op: &str,
    ) -> FireResult<CudaBuffer> {
        let out_numel = m
            .checked_mul(n)
            .ok_or_else(|| FireError::InvalidArgument(format!("{op}: output numel overflow")))?;
        let out_bytes = out_numel
            .checked_mul(out_dtype.byte_size())
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: output byte size overflow")))?;
        let out = self.pool.alloc_uninit(out_bytes)?;

        let mut a_dt = cuda_float_dtype_code(a.dtype)?;
        let mut b_dt = cuda_float_dtype_code(b.dtype)?;
        let mut out_dt = cuda_float_dtype_code(out_dtype)?;

        let (bias_owned, mut bias_ptr, mut bias_off, mut bias_dt, mut has_bias) = match bias {
            Some(bv) => {
                if bv.is_contiguous() {
                    if let Ok(code) = cuda_float_dtype_code(bv.dtype) {
                        let bbuf = self.require_scaled_mm_cuda_buf(&bv, op, "bias")?;
                        (
                            None,
                            bbuf.device_ptr(),
                            u64::try_from(bv.offset).map_err(|_| {
                                FireError::InvalidArgument(format!("{op}: bias_off overflows u64"))
                            })?,
                            code,
                            1i32,
                        )
                    } else {
                        let cast_b = self.run_cast_dtype(bv, DType::F32)?;
                        let ptr = cast_b.device_ptr();
                        (Some(cast_b), ptr, 0u64, 0i32, 1i32)
                    }
                } else {
                    let cast_b = self.run_cast_dtype(bv, DType::F32)?;
                    let ptr = cast_b.device_ptr();
                    (Some(cast_b), ptr, 0u64, 0i32, 1i32)
                }
            }
            None => (None, 0u64, 0u64, 0i32, 0i32),
        };

        let a_s = a.strides.as_slice();
        let b_s = b.strides.as_slice();
        let mut a_ptr = if k > 0 { a_buf.device_ptr() } else { 0u64 };
        let mut b_ptr = if k > 0 { b_buf.device_ptr() } else { 0u64 };
        let mut out_ptr = out.device_ptr();
        let mut a_off = u64::try_from(a.offset)
            .map_err(|_| FireError::InvalidArgument(format!("{op}: a_off overflows u64")))?;
        let mut a_s0 = u64::try_from(a_s[0])
            .map_err(|_| FireError::InvalidArgument(format!("{op}: a_s0 overflows u64")))?;
        let mut a_s1 = u64::try_from(a_s[1])
            .map_err(|_| FireError::InvalidArgument(format!("{op}: a_s1 overflows u64")))?;
        let mut b_off = u64::try_from(b.offset)
            .map_err(|_| FireError::InvalidArgument(format!("{op}: b_off overflows u64")))?;
        let mut b_s0 = u64::try_from(b_s[0])
            .map_err(|_| FireError::InvalidArgument(format!("{op}: b_s0 overflows u64")))?;
        let mut b_s1 = u64::try_from(b_s[1])
            .map_err(|_| FireError::InvalidArgument(format!("{op}: b_s1 overflows u64")))?;
        let mut m_u32 = u32::try_from(m)
            .map_err(|_| FireError::InvalidArgument(format!("{op}: m ({m}) overflows u32")))?;
        let mut k_u32 = u32::try_from(k)
            .map_err(|_| FireError::InvalidArgument(format!("{op}: k ({k}) overflows u32")))?;
        let mut n_u32 = u32::try_from(n)
            .map_err(|_| FireError::InvalidArgument(format!("{op}: n ({n}) overflows u32")))?;
        let mut sa = scale_a;
        let mut sb = scale_b;

        let grid = [n_u32.div_ceil(TILE_2D), m_u32.div_ceil(TILE_2D), 1];
        let mut args: [*mut c_void; 21] = [
            (&mut a_ptr as *mut u64).cast(),
            (&mut b_ptr as *mut u64).cast(),
            (&mut bias_ptr as *mut u64).cast(),
            (&mut out_ptr as *mut u64).cast(),
            (&mut a_off as *mut u64).cast(),
            (&mut a_s0 as *mut u64).cast(),
            (&mut a_s1 as *mut u64).cast(),
            (&mut b_off as *mut u64).cast(),
            (&mut b_s0 as *mut u64).cast(),
            (&mut b_s1 as *mut u64).cast(),
            (&mut bias_off as *mut u64).cast(),
            (&mut m_u32 as *mut u32).cast(),
            (&mut k_u32 as *mut u32).cast(),
            (&mut n_u32 as *mut u32).cast(),
            (&mut sa as *mut f32).cast(),
            (&mut sb as *mut f32).cast(),
            (&mut a_dt as *mut i32).cast(),
            (&mut b_dt as *mut i32).cast(),
            (&mut bias_dt as *mut i32).cast(),
            (&mut out_dt as *mut i32).cast(),
            (&mut has_bias as *mut i32).cast(),
        ];
        // SAFETY: All non-null buffers belong to `self.pool` with validated bounds (`bias_owned`
        // stays alive across the launch); `a_ptr`/`b_ptr` are never dereferenced when `k == 0`;
        // `bias_ptr` is only dereferenced when `has_bias != 0`; `args` matches `fire_cuda_scaled_mm`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_scaled_mm",
                CUDA_SCALED_MM_SRC,
                &[],
                grid,
                [TILE_2D, TILE_2D, 1],
                0,
                &mut args,
            )?;
        }
        drop(bias_owned);
        Ok(out)
    }

    fn cast_f32_to_out_dtype(
        &self,
        buf: CudaBuffer,
        m: usize,
        n: usize,
        out_dtype: DType,
    ) -> FireResult<CudaBuffer> {
        if out_dtype == DType::F32 {
            return Ok(buf);
        }
        let sh = Shape::new(&[m, n]);
        let st = Strides::contiguous(&sh);
        let sb = StorageBuffer::Cuda(buf);
        let view = TensorView {
            buf: &sb,
            shape: &sh,
            strides: &st,
            offset: 0,
            dtype: DType::F32,
        };
        self.run_cast_dtype(view, out_dtype)
    }

    fn add_bias_f32(
        &self,
        c_f32: CudaBuffer,
        bias: TensorView<'_>,
        m: usize,
        n: usize,
    ) -> FireResult<CudaBuffer> {
        let out_shape = Shape::new(&[m, n]);
        let out_strides = Strides::contiguous(&out_shape);
        let c_sb = StorageBuffer::Cuda(c_f32);
        let c_view = TensorView {
            buf: &c_sb,
            shape: &out_shape,
            strides: &out_strides,
            offset: 0,
            dtype: DType::F32,
        };
        if bias.dtype == DType::F32 {
            return self.run_binary_broadcast(BinaryOp::Add, c_view, bias, &out_shape);
        }
        let bias_f32 = self.run_cast_dtype(bias, DType::F32)?;
        let b_shape = Shape::new(&[n]);
        let b_strides = Strides::contiguous(&b_shape);
        let b_sb = StorageBuffer::Cuda(bias_f32);
        let b_view = TensorView {
            buf: &b_sb,
            shape: &b_shape,
            strides: &b_strides,
            offset: 0,
            dtype: DType::F32,
        };
        self.run_binary_broadcast(BinaryOp::Add, c_view, b_view, &out_shape)
    }

    fn add_bias_post_gemm(
        &self,
        out: CudaBuffer,
        bias: TensorView<'_>,
        m: usize,
        n: usize,
        out_dtype: DType,
    ) -> FireResult<CudaBuffer> {
        if out_dtype == DType::F32 {
            return self.add_bias_f32(out, bias, m, n);
        }
        let out_shape = Shape::new(&[m, n]);
        let out_strides = Strides::contiguous(&out_shape);
        let out_sb = StorageBuffer::Cuda(out);
        let out_view = TensorView {
            buf: &out_sb,
            shape: &out_shape,
            strides: &out_strides,
            offset: 0,
            dtype: out_dtype,
        };
        if bias.dtype == out_dtype {
            return self.run_binary_broadcast(BinaryOp::Add, out_view, bias, &out_shape);
        }
        let out_f32 = self.run_cast_dtype(out_view, DType::F32)?;
        let added_f32 = self.add_bias_f32(out_f32, bias, m, n)?;
        self.cast_f32_to_out_dtype(added_f32, m, n, out_dtype)
    }

    fn scale_f32_by_device_scales(
        &self,
        c_f32: CudaBuffer,
        scale_a: TensorView<'_>,
        scale_b: TensorView<'_>,
        m: usize,
        n: usize,
    ) -> FireResult<CudaBuffer> {
        let s1 = Shape::new(&[1]);
        let st1 = Strides::contiguous(&s1);
        let sa_1d = TensorView {
            buf: scale_a.buf,
            shape: &s1,
            strides: &st1,
            offset: scale_a.offset,
            dtype: DType::F32,
        };
        let sb_1d = TensorView {
            buf: scale_b.buf,
            shape: &s1,
            strides: &st1,
            offset: scale_b.offset,
            dtype: DType::F32,
        };
        let scale_ab = self.run_binary_broadcast(BinaryOp::Mul, sa_1d, sb_1d, &s1)?;
        let scale_ab_sb = StorageBuffer::Cuda(scale_ab);
        let scale_ab_view = TensorView {
            buf: &scale_ab_sb,
            shape: &s1,
            strides: &st1,
            offset: 0,
            dtype: DType::F32,
        };
        let out_shape = Shape::new(&[m, n]);
        let out_strides = Strides::contiguous(&out_shape);
        let c_sb = StorageBuffer::Cuda(c_f32);
        let c_view = TensorView {
            buf: &c_sb,
            shape: &out_shape,
            strides: &out_strides,
            offset: 0,
            dtype: DType::F32,
        };
        self.run_binary_broadcast(BinaryOp::Mul, c_view, scale_ab_view, &out_shape)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda::driver::CublasStatus;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    #[test]
    fn lt_fp8_eligibility_checks_cc_dims_dtypes_and_tn_alignment() {
        assert!(is_cublas_lt_fp8_eligible(
            (8, 9),
            16,
            32,
            48,
            DType::F8E4M3Fn,
            DType::F8E4M3Fn,
            0x1000,
            &[48, 1],
            0x2000,
            &[1, 48],
        ));
        assert!(is_cublas_lt_fp8_eligible(
            (9, 0),
            16,
            16,
            16,
            DType::F8E4M3Fn,
            DType::F8E5M2,
            0x1000,
            &[16, 1],
            0x2000,
            &[1, 16],
        ));
        assert!(is_cublas_lt_fp8_eligible(
            (8, 9),
            16,
            16,
            16,
            DType::F8E5M2,
            DType::F8E4M3Fn,
            0x1000,
            &[32, 1],
            0x2000,
            &[1, 32],
        ));

        // Pre-Ada GPUs (T4 sm_75, A100 sm_80, Ampere sm_86) use the F16 cuBLAS fallback.
        assert!(!is_cublas_lt_fp8_eligible(
            (7, 5),
            16,
            16,
            16,
            DType::F8E4M3Fn,
            DType::F8E4M3Fn,
            0x1000,
            &[16, 1],
            0x2000,
            &[1, 16],
        ));
        assert!(!is_cublas_lt_fp8_eligible(
            (8, 6),
            16,
            16,
            16,
            DType::F8E4M3Fn,
            DType::F8E4M3Fn,
            0x1000,
            &[16, 1],
            0x2000,
            &[1, 16],
        ));
        // E5M2 x E5M2 is unsupported on Ada/Hopper FP8 Tensor Cores.
        assert!(!is_cublas_lt_fp8_eligible(
            (8, 9),
            16,
            16,
            16,
            DType::F8E5M2,
            DType::F8E5M2,
            0x1000,
            &[16, 1],
            0x2000,
            &[1, 16],
        ));
        // Unaligned dims, NN layout, or unaligned device pointers fall back.
        assert!(!is_cublas_lt_fp8_eligible(
            (8, 9),
            15,
            16,
            16,
            DType::F8E4M3Fn,
            DType::F8E4M3Fn,
            0x1000,
            &[16, 1],
            0x2000,
            &[1, 16],
        ));
        assert!(!is_cublas_lt_fp8_eligible(
            (8, 9),
            16,
            16,
            16,
            DType::F8E4M3Fn,
            DType::F8E4M3Fn,
            0x1000,
            &[16, 1],
            0x2000,
            &[16, 1],
        ));
        assert!(!is_cublas_lt_fp8_eligible(
            (8, 9),
            16,
            16,
            16,
            DType::F8E4M3Fn,
            DType::F8E4M3Fn,
            0x1008,
            &[16, 1],
            0x2000,
            &[1, 16],
        ));
        assert!(!is_cublas_lt_fp8_eligible(
            (8, 9),
            16,
            16,
            16,
            DType::F8E4M3Fn,
            DType::F8E4M3Fn,
            0x1000,
            &[20, 1],
            0x2000,
            &[1, 16],
        ));
    }

    #[test]
    fn bias_epilogue_eligibility_checks_dtype_contiguity_and_alignment() {
        let sb = StorageBuffer::Meta { byte_len: 128 };
        let sh = Shape::new(&[16]);
        let contig = Strides::contiguous(&sh);
        let strided = Strides::new(&[2]);

        let v_f16 = TensorView {
            buf: &sb,
            shape: &sh,
            strides: &contig,
            offset: 0,
            dtype: DType::F16,
        };
        let v_bf16 = TensorView {
            dtype: DType::BF16,
            ..v_f16
        };
        let v_f32 = TensorView {
            dtype: DType::F32,
            ..v_f16
        };
        let v_strided = TensorView {
            strides: &strided,
            ..v_f16
        };

        assert_eq!(
            bias_epilogue_dtype(&v_f16, 0x1000, DType::F16),
            Some(CUDA_R_16F)
        );
        assert_eq!(
            bias_epilogue_dtype(&v_bf16, 0x1010, DType::BF16),
            Some(CUDA_R_16BF)
        );
        assert_eq!(bias_epilogue_dtype(&v_f16, 0x1000, DType::BF16), None);
        assert_eq!(bias_epilogue_dtype(&v_bf16, 0x1010, DType::F16), None);
        assert_eq!(bias_epilogue_dtype(&v_f16, 0x1000, DType::F32), None);
        assert_eq!(bias_epilogue_dtype(&v_bf16, 0x1010, DType::F32), None);
        assert_eq!(bias_epilogue_dtype(&v_f16, 0x1008, DType::F16), None);
        assert_eq!(bias_epilogue_dtype(&v_f32, 0x1000, DType::F32), None);
        assert_eq!(bias_epilogue_dtype(&v_strided, 0x1000, DType::F16), None);
    }

    #[test]
    fn raii_lt_guards_destroy_handles_exactly_once_on_drop() {
        static DESC_DROPS: AtomicUsize = AtomicUsize::new(0);
        static LAYOUT_DROPS: AtomicUsize = AtomicUsize::new(0);
        static PREF_DROPS: AtomicUsize = AtomicUsize::new(0);

        unsafe extern "system" fn mock_create(_h: *mut CublasLtHandle) -> CublasStatus {
            CUBLAS_STATUS_SUCCESS
        }
        unsafe extern "system" fn mock_destroy(_h: CublasLtHandle) -> CublasStatus {
            CUBLAS_STATUS_SUCCESS
        }
        unsafe extern "system" fn mock_desc_create(
            d: *mut CublasLtMatmulDesc,
            _ct: c_int,
            _st: c_int,
        ) -> CublasStatus {
            // SAFETY: Local test slot.
            unsafe { *d = 0x101usize as CublasLtMatmulDesc };
            CUBLAS_STATUS_SUCCESS
        }
        unsafe extern "system" fn mock_desc_destroy(_d: CublasLtMatmulDesc) -> CublasStatus {
            DESC_DROPS.fetch_add(1, Ordering::Relaxed);
            CUBLAS_STATUS_SUCCESS
        }
        unsafe extern "system" fn mock_desc_set(
            _d: CublasLtMatmulDesc,
            _attr: c_int,
            _buf: *const c_void,
            _sz: usize,
        ) -> CublasStatus {
            CUBLAS_STATUS_SUCCESS
        }
        unsafe extern "system" fn mock_layout_create(
            l: *mut CublasLtMatrixLayout,
            _dt: c_int,
            _r: u64,
            _c: u64,
            _ld: i64,
        ) -> CublasStatus {
            // SAFETY: Local test slot.
            unsafe { *l = 0x202usize as CublasLtMatrixLayout };
            CUBLAS_STATUS_SUCCESS
        }
        unsafe extern "system" fn mock_layout_destroy(_l: CublasLtMatrixLayout) -> CublasStatus {
            LAYOUT_DROPS.fetch_add(1, Ordering::Relaxed);
            CUBLAS_STATUS_SUCCESS
        }
        unsafe extern "system" fn mock_pref_create(
            p: *mut CublasLtMatmulPreference,
        ) -> CublasStatus {
            // SAFETY: Local test slot.
            unsafe { *p = 0x303usize as CublasLtMatmulPreference };
            CUBLAS_STATUS_SUCCESS
        }
        unsafe extern "system" fn mock_pref_destroy(_p: CublasLtMatmulPreference) -> CublasStatus {
            PREF_DROPS.fetch_add(1, Ordering::Relaxed);
            CUBLAS_STATUS_SUCCESS
        }
        unsafe extern "system" fn mock_pref_set(
            _p: CublasLtMatmulPreference,
            _attr: c_int,
            _buf: *const c_void,
            _sz: usize,
        ) -> CublasStatus {
            CUBLAS_STATUS_SUCCESS
        }
        unsafe extern "system" fn mock_heuristic(
            _h: CublasLtHandle,
            _d: CublasLtMatmulDesc,
            _a: CublasLtMatrixLayout,
            _b: CublasLtMatrixLayout,
            _c: CublasLtMatrixLayout,
            _dd: CublasLtMatrixLayout,
            _p: CublasLtMatmulPreference,
            _req: c_int,
            _res: *mut CublasLtMatmulHeuristicResult,
            ret: *mut c_int,
        ) -> CublasStatus {
            // SAFETY: Local test slot.
            unsafe { *ret = 0 };
            CUBLAS_STATUS_SUCCESS
        }
        unsafe extern "system" fn mock_matmul(
            _h: CublasLtHandle,
            _d: CublasLtMatmulDesc,
            _alpha: *const c_void,
            _a: *const c_void,
            _ad: CublasLtMatrixLayout,
            _b: *const c_void,
            _bd: CublasLtMatrixLayout,
            _beta: *const c_void,
            _c: *const c_void,
            _cd: CublasLtMatrixLayout,
            _out: *mut c_void,
            _dd: CublasLtMatrixLayout,
            _algo: *const super::super::driver::CublasLtMatmulAlgo,
            _ws: *mut c_void,
            _ws_sz: usize,
            _stream: CuStream,
        ) -> CublasStatus {
            CUBLAS_STATUS_SUCCESS
        }

        let lt = CublasLtSymbols {
            cublas_lt_create: mock_create,
            cublas_lt_destroy: mock_destroy,
            cublas_lt_matmul_desc_create: mock_desc_create,
            cublas_lt_matmul_desc_destroy: mock_desc_destroy,
            cublas_lt_matmul_desc_set_attribute: mock_desc_set,
            cublas_lt_matrix_layout_create: mock_layout_create,
            cublas_lt_matrix_layout_destroy: mock_layout_destroy,
            cublas_lt_matmul_preference_create: mock_pref_create,
            cublas_lt_matmul_preference_destroy: mock_pref_destroy,
            cublas_lt_matmul_preference_set_attribute: mock_pref_set,
            cublas_lt_matmul_algo_get_heuristic: mock_heuristic,
            cublas_lt_matmul: mock_matmul,
        };

        let d0 = DESC_DROPS.load(Ordering::Relaxed);
        let l0 = LAYOUT_DROPS.load(Ordering::Relaxed);
        let p0 = PREF_DROPS.load(Ordering::Relaxed);
        {
            let _desc = build_lt_matmul_desc(&lt, 0x1000, 0x1010, true, Some((0x2000, CUDA_R_16F)))
                .expect("desc");
            let _la = LtMatrixLayoutGuard::new(&lt, CUDA_R_8F_E4M3, 16, 16, 16).expect("la");
            let _lb = LtMatrixLayoutGuard::new(&lt, CUDA_R_8F_E4M3, 16, 16, 16).expect("lb");
            let _lc = LtMatrixLayoutGuard::new(&lt, CUDA_R_16F, 16, 16, 16).expect("lc");
            let _pref = LtMatmulPreferenceGuard::new(&lt).expect("pref");
        }
        assert_eq!(DESC_DROPS.load(Ordering::Relaxed), d0 + 1);
        assert_eq!(LAYOUT_DROPS.load(Ordering::Relaxed), l0 + 3);
        assert_eq!(PREF_DROPS.load(Ordering::Relaxed), p0 + 1);
    }

    #[test]
    fn mock_cuda_scaled_mm_host_and_device_scales_match_cpu() {
        let ctx = crate::cuda::ops_dispatch::new_mock_cuda_context(96).expect("mock cuda ctx");
        let (m, k, n) = (4usize, 6usize, 5usize);

        let a_vals: Vec<u8> = (0..(m * k))
            .map(|i| DType::f32_to_f8e4m3fn_bits(((i % 7) as f32 - 3.0) * 0.5))
            .collect();
        // Store weight `[n, k]` row-major so transposed view `b [k, n]` is col-major `[1, k]`.
        let b_vals: Vec<u8> = (0..(n * k))
            .map(|i| DType::f32_to_f8e5m2_bits(((i % 5) as f32 - 2.0) * 0.5))
            .collect();
        let bias_f32: Vec<f32> = (0..n).map(|i| 0.25 * (i as f32 + 1.0)).collect();
        let mut bias_bytes = Vec::with_capacity(n * 4);
        for &v in &bias_f32 {
            bias_bytes.extend_from_slice(&v.to_le_bytes());
        }

        let a_sh = Shape::new(&[m, k]);
        let a_st = Strides::contiguous(&a_sh);
        let b_sh = Shape::new(&[k, n]);
        let b_st = Strides::new(&[1, k]);
        let bias_sh = Shape::new(&[n]);
        let bias_st = Strides::contiguous(&bias_sh);

        let a_cpu = StorageBuffer::Cpu(crate::cpu_pool().alloc_from_bytes(&a_vals).expect("a cpu"));
        let b_cpu = StorageBuffer::Cpu(crate::cpu_pool().alloc_from_bytes(&b_vals).expect("b cpu"));
        let bias_cpu = StorageBuffer::Cpu(
            crate::cpu_pool()
                .alloc_from_bytes(&bias_bytes)
                .expect("bias cpu"),
        );

        let a_cuda = StorageBuffer::Cuda(ctx.alloc_from_bytes(&a_vals).expect("a cuda"));
        let b_cuda = StorageBuffer::Cuda(ctx.alloc_from_bytes(&b_vals).expect("b cuda"));
        let bias_cuda = StorageBuffer::Cuda(ctx.alloc_from_bytes(&bias_bytes).expect("bias cuda"));

        let va_cpu = TensorView {
            buf: &a_cpu,
            shape: &a_sh,
            strides: &a_st,
            offset: 0,
            dtype: DType::F8E4M3Fn,
        };
        let vb_cpu = TensorView {
            buf: &b_cpu,
            shape: &b_sh,
            strides: &b_st,
            offset: 0,
            dtype: DType::F8E5M2,
        };
        let vbias_cpu = TensorView {
            buf: &bias_cpu,
            shape: &bias_sh,
            strides: &bias_st,
            offset: 0,
            dtype: DType::F32,
        };

        let va_cuda = TensorView {
            buf: &a_cuda,
            ..va_cpu
        };
        let vb_cuda = TensorView {
            buf: &b_cuda,
            ..vb_cpu
        };
        let vbias_cuda = TensorView {
            buf: &bias_cuda,
            ..vbias_cpu
        };

        let (sa, sb) = (0.5f32, 0.25f32);
        let expected = crate::cpu::fp8_gemm::run_scaled_mm(
            crate::cpu_pool(),
            va_cpu,
            vb_cpu,
            sa,
            sb,
            Some(vbias_cpu),
            DType::F32,
            false,
        )
        .expect("cpu scaled_mm");
        let exp_f32 = expected.as_f32_slice();

        // 1) Host scalar scales path (`run_scaled_mm`).
        let got_host = ctx
            .run_scaled_mm(va_cuda, vb_cuda, sa, sb, Some(vbias_cuda), DType::F32, true)
            .expect("cuda run_scaled_mm");
        let got_host_f32 =
            crate::cpu::bytes_to_f32_vec(&got_host.read_to_host_bytes().expect("d2h"))
                .expect("f32 vec");
        assert_eq!(got_host_f32.len(), exp_f32.len());
        for (idx, (&g, &e)) in got_host_f32.iter().zip(exp_f32.iter()).enumerate() {
            assert!(
                (g - e).abs() <= 1e-4,
                "host-scale mismatch at {idx}: got {g}, expected {e}"
            );
        }

        // 2) Device scalar scales path (`run_scaled_mm_device_scales`, zero DtoH sync).
        let sa_dev = StorageBuffer::Cuda(ctx.alloc_from_bytes(&sa.to_le_bytes()).expect("sa dev"));
        let sb_dev = StorageBuffer::Cuda(ctx.alloc_from_bytes(&sb.to_le_bytes()).expect("sb dev"));
        let sc_sh = Shape::scalar();
        let sc_st = Strides::contiguous(&sc_sh);
        let vsa = TensorView {
            buf: &sa_dev,
            shape: &sc_sh,
            strides: &sc_st,
            offset: 0,
            dtype: DType::F32,
        };
        let vsb = TensorView {
            buf: &sb_dev,
            shape: &sc_sh,
            strides: &sc_st,
            offset: 0,
            dtype: DType::F32,
        };
        let got_dev = ctx
            .run_scaled_mm_device_scales(
                va_cuda,
                vb_cuda,
                vsa,
                vsb,
                Some(vbias_cuda),
                DType::F32,
                false,
            )
            .expect("cuda run_scaled_mm_device_scales");
        let got_dev_f32 = crate::cpu::bytes_to_f32_vec(&got_dev.read_to_host_bytes().expect("d2h"))
            .expect("f32 vec");
        for (idx, (&g, &e)) in got_dev_f32.iter().zip(exp_f32.iter()).enumerate() {
            assert!(
                (g - e).abs() <= 1e-4,
                "device-scale mismatch at {idx}: got {g}, expected {e}"
            );
        }

        // 3) BF16 and F16 output dtypes without bias.
        for &out_dt in &[DType::F16, DType::BF16] {
            let out_buf = ctx
                .run_scaled_mm(va_cuda, vb_cuda, sa, sb, None, out_dt, false)
                .expect("half/bf16 out");
            assert_eq!(out_buf.len(), m * n * out_dt.byte_size());
        }

        // 4) Empty M=0 returns 0-byte allocation cleanly.
        let empty_sh = Shape::new(&[0, k]);
        let empty_st = Strides::contiguous(&empty_sh);
        let empty_buf = StorageBuffer::Cuda(ctx.alloc_zeroed(0).expect("empty"));
        let v_empty = TensorView {
            buf: &empty_buf,
            shape: &empty_sh,
            strides: &empty_st,
            offset: 0,
            dtype: DType::F8E4M3Fn,
        };
        let empty_out = ctx
            .run_scaled_mm(v_empty, vb_cuda, sa, sb, None, DType::F32, false)
            .expect("m=0");
        assert_eq!(empty_out.len(), 0);

        // 5) K=0 with Inf device scale yields NaN (0.0 * Inf = NaN) with zero DtoH sync.
        let k0_a_sh = Shape::new(&[2, 0]);
        let k0_b_sh = Shape::new(&[0, 3]);
        let k0_a_st = Strides::contiguous(&k0_a_sh);
        let k0_b_st = Strides::contiguous(&k0_b_sh);
        let inf_dev = StorageBuffer::Cuda(
            ctx.alloc_from_bytes(&f32::INFINITY.to_le_bytes())
                .expect("inf dev"),
        );
        let v_inf = TensorView {
            buf: &inf_dev,
            shape: &sc_sh,
            strides: &sc_st,
            offset: 0,
            dtype: DType::F32,
        };
        let k0_out = ctx
            .run_scaled_mm_device_scales(
                TensorView {
                    buf: &empty_buf,
                    shape: &k0_a_sh,
                    strides: &k0_a_st,
                    offset: 0,
                    dtype: DType::F8E4M3Fn,
                },
                TensorView {
                    buf: &empty_buf,
                    shape: &k0_b_sh,
                    strides: &k0_b_st,
                    offset: 0,
                    dtype: DType::F8E4M3Fn,
                },
                v_inf,
                vsb,
                None,
                DType::F32,
                false,
            )
            .expect("k=0 device inf scale");
        let k0_f32 =
            crate::cpu::bytes_to_f32_vec(&k0_out.read_to_host_bytes().expect("d2h")).expect("f32");
        assert_eq!(k0_f32.len(), 6);
        assert!(k0_f32.iter().all(|v| v.is_nan()));
    }

    #[test]
    fn cublas_lt_fp8_algo_cache_f32_c_layout_and_prealloc_gate() -> FireResult<()> {
        use crate::cuda::async_rt::{set_current_cuda_stream, CudaGraph, CudaStream};
        use crate::cuda::driver::{
            CuDevice, CuResult, CublasHandle, CublasLtMatmulAlgo, CublasOperation, CublasSymbols,
            LoadedCublas, LoadedCudaDriver, CUDA_SUCCESS,
        };
        use crate::cuda::pool::mock_vram::{
            mock_async_symbols, mock_runtime_symbols, MOCK_ASYNC_TEST_LOCK,
        };
        use crate::cuda::{
            install_mock_device_properties, remove_mock_device_properties, CudaDeviceProperties,
        };
        use std::sync::{Arc, Mutex, OnceLock};

        static HEURISTIC_CALLS: AtomicUsize = AtomicUsize::new(0);
        static MATMUL_CALLS: AtomicUsize = AtomicUsize::new(0);
        static LAST_C_NULL: AtomicUsize = AtomicUsize::new(0);
        static LAYOUT_CREATES: AtomicUsize = AtomicUsize::new(0);
        static LAYOUT_DESTROYS: AtomicUsize = AtomicUsize::new(0);
        static DESC_CREATES: AtomicUsize = AtomicUsize::new(0);
        static DESC_DESTROYS: AtomicUsize = AtomicUsize::new(0);
        static LT_DESTROYS: AtomicUsize = AtomicUsize::new(0);
        static DESTROY_AFTER_LT_DESTROY: AtomicUsize = AtomicUsize::new(0);
        static FAIL_BIAS_SET: AtomicBool = AtomicBool::new(false);
        static LAYOUT_DTS: OnceLock<Mutex<Vec<c_int>>> = OnceLock::new();
        static DESC_PTR_ATTRS: OnceLock<Mutex<Vec<(c_int, u64)>>> = OnceLock::new();
        static NEXT_LAYOUT: AtomicUsize = AtomicUsize::new(0x3100);
        static NEXT_DESC: AtomicUsize = AtomicUsize::new(0x6300);

        fn layout_dts() -> &'static Mutex<Vec<c_int>> {
            LAYOUT_DTS.get_or_init(|| Mutex::new(Vec::new()))
        }
        fn desc_ptr_attrs() -> &'static Mutex<Vec<(c_int, u64)>> {
            DESC_PTR_ATTRS.get_or_init(|| Mutex::new(Vec::new()))
        }

        unsafe extern "system" fn count_1024(c: *mut c_int) -> CuResult {
            // SAFETY: Valid output slot.
            unsafe { *c = 1024 };
            CUDA_SUCCESS
        }
        unsafe extern "system" fn dev_1024(d: *mut CuDevice, o: c_int) -> CuResult {
            if !(0..1024).contains(&o) {
                return 101;
            }
            // SAFETY: Valid output slot.
            unsafe { *d = o };
            CUDA_SUCCESS
        }
        unsafe extern "system" fn cb_create(h: *mut CublasHandle) -> CublasStatus {
            // SAFETY: Valid output slot.
            unsafe { *h = 0x6100usize as CublasHandle };
            CUBLAS_STATUS_SUCCESS
        }
        unsafe extern "system" fn cb_destroy(_: CublasHandle) -> CublasStatus {
            CUBLAS_STATUS_SUCCESS
        }
        unsafe extern "system" fn cb_sgemm(
            _: CublasHandle,
            _: CublasOperation,
            _: CublasOperation,
            _: c_int,
            _: c_int,
            _: c_int,
            _: *const f32,
            _: *const f32,
            _: c_int,
            _: *const f32,
            _: c_int,
            _: *const f32,
            _: *mut f32,
            _: c_int,
        ) -> CublasStatus {
            CUBLAS_STATUS_SUCCESS
        }
        unsafe extern "system" fn lt_create(h: *mut CublasLtHandle) -> CublasStatus {
            // SAFETY: Valid output slot.
            unsafe { *h = 0x6200usize as CublasLtHandle };
            CUBLAS_STATUS_SUCCESS
        }
        unsafe extern "system" fn lt_destroy(_: CublasLtHandle) -> CublasStatus {
            LT_DESTROYS.fetch_add(1, Ordering::Relaxed);
            CUBLAS_STATUS_SUCCESS
        }
        unsafe extern "system" fn lt_dc(
            d: *mut CublasLtMatmulDesc,
            _: c_int,
            _: c_int,
        ) -> CublasStatus {
            DESC_CREATES.fetch_add(1, Ordering::Relaxed);
            let id = NEXT_DESC.fetch_add(16, Ordering::Relaxed);
            // SAFETY: Valid output slot.
            unsafe { *d = id as CublasLtMatmulDesc };
            CUBLAS_STATUS_SUCCESS
        }
        unsafe extern "system" fn lt_dd(_: CublasLtMatmulDesc) -> CublasStatus {
            if LT_DESTROYS.load(Ordering::Relaxed) > 0 {
                DESTROY_AFTER_LT_DESTROY.fetch_add(1, Ordering::Relaxed);
            }
            DESC_DESTROYS.fetch_add(1, Ordering::Relaxed);
            CUBLAS_STATUS_SUCCESS
        }
        unsafe extern "system" fn lt_ds(
            _: CublasLtMatmulDesc,
            attr: c_int,
            buf: *const c_void,
            sz: usize,
        ) -> CublasStatus {
            if attr == CUBLASLT_MATMUL_DESC_BIAS_POINTER && FAIL_BIAS_SET.load(Ordering::Relaxed) {
                return 1;
            }
            if matches!(
                attr,
                CUBLASLT_MATMUL_DESC_A_SCALE_POINTER
                    | CUBLASLT_MATMUL_DESC_B_SCALE_POINTER
                    | CUBLASLT_MATMUL_DESC_BIAS_POINTER
            ) && sz == size_of::<*const c_void>()
                && !buf.is_null()
            {
                // SAFETY: Caller passes a pointer to a `*const c_void` attribute value.
                let ptr_val =
                    unsafe { ptr::read_unaligned(buf.cast::<*const c_void>()) } as usize as u64;
                desc_ptr_attrs().lock().unwrap().push((attr, ptr_val));
            }
            CUBLAS_STATUS_SUCCESS
        }
        unsafe extern "system" fn lt_lc(
            l: *mut CublasLtMatrixLayout,
            dt: c_int,
            _: u64,
            _: u64,
            _: i64,
        ) -> CublasStatus {
            LAYOUT_CREATES.fetch_add(1, Ordering::Relaxed);
            layout_dts().lock().unwrap().push(dt);
            let id = NEXT_LAYOUT.fetch_add(16, Ordering::Relaxed);
            // SAFETY: Valid output slot.
            unsafe { *l = id as CublasLtMatrixLayout };
            CUBLAS_STATUS_SUCCESS
        }
        unsafe extern "system" fn lt_ld(_: CublasLtMatrixLayout) -> CublasStatus {
            if LT_DESTROYS.load(Ordering::Relaxed) > 0 {
                DESTROY_AFTER_LT_DESTROY.fetch_add(1, Ordering::Relaxed);
            }
            LAYOUT_DESTROYS.fetch_add(1, Ordering::Relaxed);
            CUBLAS_STATUS_SUCCESS
        }
        unsafe extern "system" fn lt_pc(p: *mut CublasLtMatmulPreference) -> CublasStatus {
            // SAFETY: Valid output slot.
            unsafe { *p = 0x6400usize as CublasLtMatmulPreference };
            CUBLAS_STATUS_SUCCESS
        }
        unsafe extern "system" fn lt_pd(_: CublasLtMatmulPreference) -> CublasStatus {
            CUBLAS_STATUS_SUCCESS
        }
        unsafe extern "system" fn lt_ps(
            _: CublasLtMatmulPreference,
            _: c_int,
            _: *const c_void,
            _: usize,
        ) -> CublasStatus {
            CUBLAS_STATUS_SUCCESS
        }
        unsafe extern "system" fn lt_he(
            _: CublasLtHandle,
            _: CublasLtMatmulDesc,
            _: CublasLtMatrixLayout,
            _: CublasLtMatrixLayout,
            _: CublasLtMatrixLayout,
            _: CublasLtMatrixLayout,
            _: CublasLtMatmulPreference,
            _: c_int,
            res: *mut CublasLtMatmulHeuristicResult,
            ret: *mut c_int,
        ) -> CublasStatus {
            HEURISTIC_CALLS.fetch_add(1, Ordering::Relaxed);
            // SAFETY: Caller provides valid single-entry result and count slots.
            unsafe {
                (*res).algo = CublasLtMatmulAlgo { data: [42; 8] };
                (*res).workspace_size = 0;
                (*res).state = CUBLAS_STATUS_SUCCESS;
                *ret = 1;
            }
            CUBLAS_STATUS_SUCCESS
        }
        unsafe extern "system" fn lt_mm(
            _: CublasLtHandle,
            _: CublasLtMatmulDesc,
            _: *const c_void,
            _: *const c_void,
            _: CublasLtMatrixLayout,
            _: *const c_void,
            _: CublasLtMatrixLayout,
            _: *const c_void,
            c: *const c_void,
            _: CublasLtMatrixLayout,
            _: *mut c_void,
            _: CublasLtMatrixLayout,
            _: *const CublasLtMatmulAlgo,
            _: *mut c_void,
            _: usize,
            _: CuStream,
        ) -> CublasStatus {
            MATMUL_CALLS.fetch_add(1, Ordering::Relaxed);
            LAST_C_NULL.store(usize::from(c.is_null()), Ordering::Relaxed);
            CUBLAS_STATUS_SUCCESS
        }

        let _lock = MOCK_ASYNC_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        HEURISTIC_CALLS.store(0, Ordering::Relaxed);
        MATMUL_CALLS.store(0, Ordering::Relaxed);
        LAST_C_NULL.store(0, Ordering::Relaxed);
        LAYOUT_CREATES.store(0, Ordering::Relaxed);
        LAYOUT_DESTROYS.store(0, Ordering::Relaxed);
        DESC_CREATES.store(0, Ordering::Relaxed);
        DESC_DESTROYS.store(0, Ordering::Relaxed);
        LT_DESTROYS.store(0, Ordering::Relaxed);
        DESTROY_AFTER_LT_DESTROY.store(0, Ordering::Relaxed);
        FAIL_BIAS_SET.store(false, Ordering::Relaxed);
        layout_dts().lock().unwrap().clear();
        desc_ptr_attrs().lock().unwrap().clear();

        let ord = 870usize;
        struct PropsGuard(usize);
        impl Drop for PropsGuard {
            fn drop(&mut self) {
                let _ = remove_mock_device_properties(self.0);
            }
        }
        install_mock_device_properties(CudaDeviceProperties::new(
            ord,
            "Mock L4 Ada",
            8,
            9,
            24 * 1024 * 1024 * 1024,
            58,
            1024,
            32,
        ));
        let _pg = PropsGuard(ord);

        let mut d_syms = mock_runtime_symbols();
        d_syms.cu_device_get_count = count_1024;
        d_syms.cu_device_get = dev_1024;
        let drv = Arc::new(LoadedCudaDriver::from_symbols_with_async(
            d_syms,
            mock_async_symbols(),
        ));
        let cublas = LoadedCublas::from_symbols_with_lt(
            CublasSymbols {
                cublas_create: cb_create,
                cublas_destroy: cb_destroy,
                cublas_set_stream: None,
                cublas_set_workspace: None,
                cublas_sgemm: cb_sgemm,
                cublas_sgemm_strided_batched: None,
                cublas_gemm_ex: None,
                cublas_gemm_strided_batched_ex: None,
            },
            CublasLtSymbols {
                cublas_lt_create: lt_create,
                cublas_lt_destroy: lt_destroy,
                cublas_lt_matmul_desc_create: lt_dc,
                cublas_lt_matmul_desc_destroy: lt_dd,
                cublas_lt_matmul_desc_set_attribute: lt_ds,
                cublas_lt_matrix_layout_create: lt_lc,
                cublas_lt_matrix_layout_destroy: lt_ld,
                cublas_lt_matmul_preference_create: lt_pc,
                cublas_lt_matmul_preference_destroy: lt_pd,
                cublas_lt_matmul_preference_set_attribute: lt_ps,
                cublas_lt_matmul_algo_get_heuristic: lt_he,
                cublas_lt_matmul: lt_mm,
            },
        );
        let ctx = CudaContext::from_parts(ord, Arc::clone(&drv), None, Some(cublas), None)?;

        let a_buf = ctx.alloc_zeroed(16 * 16)?;
        let b_buf = ctx.alloc_zeroed(16 * 16)?;
        let a_sb = StorageBuffer::Cuda(a_buf);
        let b_sb = StorageBuffer::Cuda(b_buf);
        let sh = Shape::new(&[16, 16]);
        let a_st = Strides::contiguous(&sh);
        let b_st = Strides::new(&[1, 16]);
        let va = TensorView {
            buf: &a_sb,
            shape: &sh,
            strides: &a_st,
            offset: 0,
            dtype: DType::F8E4M3Fn,
        };
        let vb = TensorView {
            buf: &b_sb,
            shape: &sh,
            strides: &b_st,
            offset: 0,
            dtype: DType::F8E4M3Fn,
        };

        let sa1_buf = ctx.alloc_from_bytes(&1.0f32.to_le_bytes())?;
        let sb1_buf = ctx.alloc_from_bytes(&1.0f32.to_le_bytes())?;
        let sa2_buf = ctx.alloc_from_bytes(&0.5f32.to_le_bytes())?;
        let sb2_buf = ctx.alloc_from_bytes(&2.0f32.to_le_bytes())?;
        let (sa1_ptr, sb1_ptr) = (sa1_buf.device_ptr(), sb1_buf.device_ptr());
        let (sa2_ptr, sb2_ptr) = (sa2_buf.device_ptr(), sb2_buf.device_ptr());
        assert_ne!(sa1_ptr, sa2_ptr);
        assert_ne!(sb1_ptr, sb2_ptr);
        let (sa1_sb, sb1_sb) = (StorageBuffer::Cuda(sa1_buf), StorageBuffer::Cuda(sb1_buf));
        let (sa2_sb, sb2_sb) = (StorageBuffer::Cuda(sa2_buf), StorageBuffer::Cuda(sb2_buf));
        let sc_sh = Shape::scalar();
        let sc_st = Strides::contiguous(&sc_sh);
        fn mk_view<'a>(
            buf: &'a StorageBuffer,
            shape: &'a Shape,
            strides: &'a Strides,
            dtype: DType,
        ) -> TensorView<'a> {
            TensorView {
                buf,
                shape,
                strides,
                offset: 0,
                dtype,
            }
        }

        // First device-scale call: out_dtype=F32 uses c_layout=BF16, d_layout=F32, C=NULL,
        // and caches layouts + descriptor + heuristic algorithm.
        let _out1 = ctx.run_scaled_mm_device_scales(
            va,
            vb,
            mk_view(&sa1_sb, &sc_sh, &sc_st, DType::F32),
            mk_view(&sb1_sb, &sc_sh, &sc_st, DType::F32),
            None,
            DType::F32,
            true,
        )?;
        assert_eq!(LAYOUT_CREATES.load(Ordering::Relaxed), 4);
        assert_eq!(DESC_CREATES.load(Ordering::Relaxed), 1);
        assert_eq!(HEURISTIC_CALLS.load(Ordering::Relaxed), 1);
        assert_eq!(MATMUL_CALLS.load(Ordering::Relaxed), 1);
        assert_eq!(LAST_C_NULL.load(Ordering::Relaxed), 1);
        assert_eq!(
            layout_dts().lock().unwrap().as_slice(),
            &[CUDA_R_8F_E4M3, CUDA_R_8F_E4M3, CUDA_R_16BF, CUDA_R_32F]
        );
        assert_eq!(
            desc_ptr_attrs().lock().unwrap().as_slice(),
            &[
                (CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, sb1_ptr),
                (CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, sa1_ptr),
            ]
        );

        // Second identical-shape call with different scale pointers hits the cached plan:
        // zero new layouts/descs/heuristics, updating only A_SCALE_POINTER and B_SCALE_POINTER.
        desc_ptr_attrs().lock().unwrap().clear();
        let _out2 = ctx.run_scaled_mm_device_scales(
            va,
            vb,
            mk_view(&sa2_sb, &sc_sh, &sc_st, DType::F32),
            mk_view(&sb2_sb, &sc_sh, &sc_st, DType::F32),
            None,
            DType::F32,
            true,
        )?;
        assert_eq!(LAYOUT_CREATES.load(Ordering::Relaxed), 4);
        assert_eq!(DESC_CREATES.load(Ordering::Relaxed), 1);
        assert_eq!(HEURISTIC_CALLS.load(Ordering::Relaxed), 1);
        assert_eq!(MATMUL_CALLS.load(Ordering::Relaxed), 2);
        assert_eq!(LAYOUT_DESTROYS.load(Ordering::Relaxed), 0);
        assert_eq!(DESC_DESTROYS.load(Ordering::Relaxed), 0);
        assert_eq!(
            desc_ptr_attrs().lock().unwrap().as_slice(),
            &[
                (CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, sb2_ptr),
                (CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, sa2_ptr),
            ]
        );

        // Host-scale call with matching shape reuses the same cached plain plan.
        let _out_host = ctx.run_scaled_mm(va, vb, 0.5, 2.0, None, DType::F32, true)?;
        assert_eq!(LAYOUT_CREATES.load(Ordering::Relaxed), 4);
        assert_eq!(DESC_CREATES.load(Ordering::Relaxed), 1);
        assert_eq!(HEURISTIC_CALLS.load(Ordering::Relaxed), 1);
        assert_eq!(MATMUL_CALLS.load(Ordering::Relaxed), 3);

        // Bias-epilogue plan cache updates A_SCALE_POINTER, B_SCALE_POINTER, and BIAS_POINTER.
        let bias1_buf = ctx.alloc_zeroed(16 * 2)?;
        let bias2_buf = ctx.alloc_zeroed(16 * 2)?;
        let (bias1_ptr, bias2_ptr) = (bias1_buf.device_ptr(), bias2_buf.device_ptr());
        assert_ne!(bias1_ptr, bias2_ptr);
        let (bias1_sb, bias2_sb) = (
            StorageBuffer::Cuda(bias1_buf),
            StorageBuffer::Cuda(bias2_buf),
        );
        let bias_sh = Shape::new(&[16]);
        let bias_st = Strides::contiguous(&bias_sh);
        let _out3 = ctx.run_scaled_mm_device_scales(
            va,
            vb,
            mk_view(&sa1_sb, &sc_sh, &sc_st, DType::F32),
            mk_view(&sb1_sb, &sc_sh, &sc_st, DType::F32),
            Some(mk_view(&bias1_sb, &bias_sh, &bias_st, DType::F16)),
            DType::F16,
            true,
        )?;
        assert_eq!(LAYOUT_CREATES.load(Ordering::Relaxed), 8);
        assert_eq!(DESC_CREATES.load(Ordering::Relaxed), 2);
        assert_eq!(HEURISTIC_CALLS.load(Ordering::Relaxed), 2);
        assert_eq!(MATMUL_CALLS.load(Ordering::Relaxed), 4);
        assert_eq!(LAST_C_NULL.load(Ordering::Relaxed), 0);

        desc_ptr_attrs().lock().unwrap().clear();
        let _out4 = ctx.run_scaled_mm_device_scales(
            va,
            vb,
            mk_view(&sa2_sb, &sc_sh, &sc_st, DType::F32),
            mk_view(&sb2_sb, &sc_sh, &sc_st, DType::F32),
            Some(mk_view(&bias2_sb, &bias_sh, &bias_st, DType::F16)),
            DType::F16,
            true,
        )?;
        assert_eq!(LAYOUT_CREATES.load(Ordering::Relaxed), 8);
        assert_eq!(DESC_CREATES.load(Ordering::Relaxed), 2);
        assert_eq!(HEURISTIC_CALLS.load(Ordering::Relaxed), 2);
        assert_eq!(MATMUL_CALLS.load(Ordering::Relaxed), 5);
        assert_eq!(
            desc_ptr_attrs().lock().unwrap().as_slice(),
            &[
                (CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, sb2_ptr),
                (CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, sa2_ptr),
                (CUBLASLT_MATMUL_DESC_BIAS_POINTER, bias2_ptr),
            ]
        );

        // Cached `key_bias` plan whose `BIAS_POINTER` update fails is evicted and falls through
        // cleanly to `key_plain` (`fused_bias == false`).
        let StorageBuffer::Cuda(ref a_raw) = a_sb else {
            unreachable!();
        };
        let StorageBuffer::Cuda(ref b_raw) = b_sb else {
            unreachable!();
        };
        let StorageBuffer::Cuda(ref sa2_raw) = sa2_sb else {
            unreachable!();
        };
        let StorageBuffer::Cuda(ref sb2_raw) = sb2_sb else {
            unreachable!();
        };
        let dev_scales2 = ScaleSource::Device {
            a_view: mk_view(&sa2_sb, &sc_sh, &sc_st, DType::F32),
            a_buf: sa2_raw,
            a_ptr: sa2_ptr,
            b_view: mk_view(&sb2_sb, &sc_sh, &sc_st, DType::F32),
            b_buf: sb2_raw,
            b_ptr: sb2_ptr,
        };
        FAIL_BIAS_SET.store(true, Ordering::Relaxed);
        let fallback_res = ctx.try_cublas_lt_fp8_matmul(
            va,
            a_raw,
            vb,
            b_raw,
            &dev_scales2,
            Some(mk_view(&bias2_sb, &bias_sh, &bias_st, DType::F16)),
            DType::F16,
            true,
            16,
            16,
            16,
            "test_bias_attr_err",
        );
        FAIL_BIAS_SET.store(false, Ordering::Relaxed);
        assert!(matches!(fallback_res?, Some((_, false))));
        assert_eq!(DESC_DESTROYS.load(Ordering::Relaxed), 1);
        assert_eq!(LAYOUT_DESTROYS.load(Ordering::Relaxed), 4);
        assert_eq!(HEURISTIC_CALLS.load(Ordering::Relaxed), 3);
        assert_eq!(MATMUL_CALLS.load(Ordering::Relaxed), 6);

        // Graph capture + host scales short-circuits BEFORE allocating `out`.
        let prev = set_current_cuda_stream(CudaStream::default_for(ord));
        let graph = CudaGraph::new_with_driver(ord, Arc::clone(&drv));
        graph.capture_begin(None)?;
        let allocs_before = ctx.memory_stats().alloc_calls;
        let res = ctx.try_cublas_lt_fp8_matmul(
            va,
            a_raw,
            vb,
            b_raw,
            &ScaleSource::Host(1.0, 1.0),
            None,
            DType::F32,
            true,
            16,
            16,
            16,
            "test",
        )?;
        assert!(res.is_none());
        assert_eq!(ctx.memory_stats().alloc_calls, allocs_before);
        graph.capture_end()?;
        let _ = set_current_cuda_stream(prev);

        // Dropping `CudaContext` destroys all cached layouts and descriptors before `lt_destroy`.
        drop(ctx);
        assert_eq!(LT_DESTROYS.load(Ordering::Relaxed), 1);
        assert_eq!(
            LAYOUT_DESTROYS.load(Ordering::Relaxed),
            LAYOUT_CREATES.load(Ordering::Relaxed)
        );
        assert_eq!(
            DESC_DESTROYS.load(Ordering::Relaxed),
            DESC_CREATES.load(Ordering::Relaxed)
        );
        assert_eq!(DESTROY_AFTER_LT_DESTROY.load(Ordering::Relaxed), 0);
        Ok(())
    }
}
