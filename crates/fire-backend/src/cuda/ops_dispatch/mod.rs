//! CUDA context registry, shared launch validation helpers, and modular `CudaContext`
//! kernel dispatchers organized by functional domain.

mod argext;
mod core_dtype17;
mod core_quant;
#[cfg(test)]
mod core_tests;
mod embed_fast;
mod flash_attention;
mod flash_mock_tests;
mod flex_attention;
#[cfg(test)]
mod flex_sparse_tests;
mod fp8_quant;
mod fractional_sparse;
mod grad_scaler;
pub mod kv_decode;
mod kv_decode_prefill;
mod mock_dispatch_ext;
mod mock_dispatch_perf;
pub(crate) mod mock_math;
mod mock_runtime;
mod moe_longtail;
mod muon;
mod muon_fast;
#[cfg(test)]
mod perf_v5_tests;
mod reduce_scatter;
mod rope_rms_norm;
pub mod sampling;
mod scan_index_pred;
mod spatial_bwd;
mod spatial_fft;
mod strided_compare;
mod strided_compare_mock;
mod training_mock;
mod training_norm_embed;
mod training_pointwise;
#[cfg(test)]
mod training_tests;

pub use flex_attention::FlexAttentionCudaParams;
pub(crate) use grad_scaler::{CudaUnscaleBuf, CudaUnscaleItem};
pub(crate) use muon::CudaMuonStepParams;
pub use sampling::MultinomialRngInput;
pub(crate) use training_pointwise::CudaAdamwF32MultiItem;

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Arc, Mutex, OnceLock};

use fire_types::{FireError, FireResult};

use crate::cuda::pool::CudaBuffer;
use crate::cuda::CudaContext;
use crate::{StorageBuffer, TensorView};

pub(super) const BLOCK_1D: u32 = 256;
pub(super) const TILE_2D: u32 = 16;
pub(super) const MAX_GRID_X: usize = 65_535;
pub(super) const MAX_RANK: usize = 8;

pub(super) enum CudaBufRef<'a> {
    Borrowed(&'a CudaBuffer),
    Owned(CudaBuffer),
}

impl CudaBufRef<'_> {
    #[inline]
    pub(super) fn as_buf(&self) -> &CudaBuffer {
        match self {
            Self::Borrowed(b) => b,
            Self::Owned(b) => b,
        }
    }

    #[inline]
    pub(super) fn device_ptr(&self) -> u64 {
        self.as_buf().device_ptr()
    }
}

static CUDA_CONTEXT_REGISTRY: OnceLock<Mutex<HashMap<usize, Arc<CudaContext>>>> = OnceLock::new();

/// Returns an already-initialized [`CudaContext`] for `ordinal` without creating one.
pub fn existing_cuda_context(ordinal: usize) -> Option<Arc<CudaContext>> {
    CUDA_CONTEXT_REGISTRY.get().and_then(|registry| {
        registry
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&ordinal)
            .cloned()
    })
}

/// Returns a snapshot of all currently initialized [`CudaContext`] instances.
pub fn existing_cuda_contexts() -> Vec<Arc<CudaContext>> {
    CUDA_CONTEXT_REGISTRY
        .get()
        .map(|registry| {
            registry
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .values()
                .cloned()
                .collect()
        })
        .unwrap_or_default()
}

/// Returns a lazily initialized shared [`CudaContext`] for `cuda:<ordinal>`.
///
/// Checks already-installed contexts (including test-injected mock contexts) before querying
/// cached driver discovery. Returns `Err(FireError::BackendUnavailable(_))` cleanly whenever CUDA
/// drivers or the requested device ordinal are unavailable on the current host, without panicking
/// or poisoning cache state.
pub fn cuda_context_for_ordinal(ordinal: usize) -> FireResult<Arc<CudaContext>> {
    if let Some(existing) = existing_cuda_context(ordinal) {
        return Ok(existing);
    }
    // Fast-path check against cached discovery so unavailable hosts never re-probe `dlopen`.
    if crate::cuda::cuda_device_info(ordinal).is_none() {
        return Err(FireError::BackendUnavailable(format!(
            "CUDA device cuda:{ordinal} is not available on this host"
        )));
    }

    let created = CudaContext::try_new(ordinal)?;
    let registry = CUDA_CONTEXT_REGISTRY.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = registry.lock().unwrap_or_else(|e| e.into_inner());
    let entry = guard.entry(ordinal).or_insert(created);
    Ok(Arc::clone(entry))
}

/// Installs a [`CudaContext`] (typically a host-RAM mock context from [`new_mock_cuda_context`])
/// for `cuda:<ordinal>` in the global per-ordinal registry, returning any previously installed
/// context. Intended for integration and dispatcher tests on hosts without NVIDIA GPUs.
pub fn install_test_cuda_context(
    ordinal: usize,
    ctx: Arc<CudaContext>,
) -> Option<Arc<CudaContext>> {
    let registry = CUDA_CONTEXT_REGISTRY.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = registry.lock().unwrap_or_else(|e| e.into_inner());
    guard.insert(ordinal, ctx)
}

/// Removes and returns any registered [`CudaContext`] for `cuda:<ordinal>`.
pub fn remove_test_cuda_context(ordinal: usize) -> Option<Arc<CudaContext>> {
    CUDA_CONTEXT_REGISTRY.get().and_then(|registry| {
        registry
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&ordinal)
    })
}

/// RAII guard for test-injected CUDA contexts that removes (or restores) the ordinal on [`Drop`],
/// ensuring assertion panics never leave a mock ordinal installed in the global registry.
#[cfg(test)]
pub(crate) struct MockCudaContextGuard {
    ordinal: usize,
    previous: Option<Arc<CudaContext>>,
    active: bool,
}

#[cfg(test)]
impl MockCudaContextGuard {
    pub(crate) fn install(ordinal: usize, ctx: Arc<CudaContext>) -> Self {
        let previous = install_test_cuda_context(ordinal, ctx);
        Self {
            ordinal,
            previous,
            active: true,
        }
    }

    pub(crate) fn previous(&self) -> Option<&Arc<CudaContext>> {
        self.previous.as_ref()
    }

    pub(crate) fn remove(mut self) -> Option<Arc<CudaContext>> {
        self.active = false;
        let removed = remove_test_cuda_context(self.ordinal);
        if let Some(prev) = self.previous.take() {
            let _ = install_test_cuda_context(self.ordinal, prev);
        }
        removed
    }
}

#[cfg(test)]
impl Drop for MockCudaContextGuard {
    fn drop(&mut self) {
        if self.active {
            self.active = false;
            let _ = remove_test_cuda_context(self.ordinal);
            if let Some(prev) = self.previous.take() {
                let _ = install_test_cuda_context(self.ordinal, prev);
            }
        }
    }
}

/// Creates a self-contained host-RAM-backed mock [`CudaContext`] for `cuda:<ordinal>` with
/// simulated VRAM, NVRTC PTX cache, cuBLAS SGEMM, and real-math mock kernel execution.
///
/// Enables end-to-end `Device::Cuda(ordinal)` dispatcher and integration testing on hosts without
/// physical NVIDIA CUDA hardware.
pub fn new_mock_cuda_context(ordinal: usize) -> FireResult<Arc<CudaContext>> {
    mock_runtime::new_mock_cuda_context(ordinal)
}

/// Alias for [`new_mock_cuda_context`] for test suites constructing mock CUDA contexts.
pub fn create_mock_cuda_context_for_test(ordinal: usize) -> FireResult<Arc<CudaContext>> {
    new_mock_cuda_context(ordinal)
}

/// Returns the cumulative number of kernel and cuBLAS launches executed by the built-in mock CUDA
/// runtime (diagnostic counter for tests).
pub fn mock_cuda_launch_count() -> usize {
    mock_runtime::launch_count()
}

/// Returns the cumulative number of kernel and cuBLAS launches executed by the built-in mock CUDA
/// runtime on the calling thread (race-free diagnostic counter for parallel tests).
pub fn mock_cuda_thread_launch_count() -> usize {
    mock_runtime::thread_launch_count()
}

impl CudaBuffer {
    /// Copies all logical bytes from device VRAM to a host `Vec<u8>` via `cuMemcpyDtoH_v2`.
    ///
    /// Complements [`CudaBuffer::write_from_host_bytes`] and aliases [`CudaBuffer::read_to_host_bytes`].
    #[inline]
    pub fn copy_to_host_bytes(&self) -> FireResult<Vec<u8>> {
        self.read_to_host_bytes()
    }
}

#[inline]
pub(super) fn arg_ptr<T>(val: &mut T) -> *mut c_void {
    (val as *mut T).cast::<c_void>()
}

#[inline]
pub(super) fn checked_u32(val: usize, op: &str, name: &str) -> FireResult<u32> {
    u32::try_from(val)
        .map_err(|_| FireError::InvalidArgument(format!("{op}: {name} ({val}) overflows u32")))
}

#[inline]
pub(super) fn checked_u64(val: usize, op: &str, name: &str) -> FireResult<u64> {
    u64::try_from(val)
        .map_err(|_| FireError::InvalidArgument(format!("{op}: {name} ({val}) overflows u64")))
}

#[inline]
pub(super) fn checked_elem_bytes(
    count: usize,
    elem_bytes: usize,
    op: &str,
    label: &str,
) -> FireResult<usize> {
    count.checked_mul(elem_bytes).ok_or_else(|| {
        FireError::InvalidArgument(format!(
            "{op}: byte size overflow for {label} ({count} * {elem_bytes})"
        ))
    })
}

#[inline]
pub(super) fn checked_range_bytes(
    offset: usize,
    count: usize,
    elem_bytes: usize,
    op: &str,
    label: &str,
) -> FireResult<usize> {
    let end = offset.checked_add(count).ok_or_else(|| {
        FireError::InvalidArgument(format!(
            "{op}: element offset+count overflow for {label} ({offset} + {count})"
        ))
    })?;
    checked_elem_bytes(end, elem_bytes, op, label)
}

#[inline]
pub(super) fn grid_1d_block(total: usize, block_x: u32, op: &str) -> FireResult<[u32; 3]> {
    let bx = usize::try_from(block_x).map_err(|_| {
        FireError::InvalidArgument(format!("{op}: invalid 1D block size {block_x}"))
    })?;
    if bx == 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op}: 1D block size must be non-zero"
        )));
    }
    let blocks = total.div_ceil(bx);
    let gx = u32::try_from(blocks).map_err(|_| {
        FireError::InvalidArgument(format!(
            "{op}: 1D grid dimension {blocks} overflows u32 for {total} work items"
        ))
    })?;
    Ok([gx, 1, 1])
}

#[inline]
pub(super) fn grid_1d_unclamped(total: usize, op: &str) -> FireResult<[u32; 3]> {
    grid_1d_block(total, BLOCK_1D, op)
}

#[inline]
pub(super) fn grid_1d_strided(total: usize, op: &str) -> FireResult<[u32; 3]> {
    let blocks = total.div_ceil(BLOCK_1D as usize).clamp(1, MAX_GRID_X);
    let gx = u32::try_from(blocks).map_err(|_| {
        FireError::InvalidArgument(format!("{op}: 1D grid dimension {blocks} overflows u32"))
    })?;
    Ok([gx, 1, 1])
}

#[inline]
pub(super) fn grid_2d(cols: u32, rows: u32, batch: u32) -> [u32; 3] {
    [cols.div_ceil(TILE_2D), rows.div_ceil(TILE_2D), batch]
}

#[inline]
pub(super) fn ensure_buf_capacity(
    buf: &CudaBuffer,
    required_bytes: usize,
    op: &str,
    label: &str,
) -> FireResult<()> {
    if buf.len() < required_bytes {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: buffer '{label}' too small: got {} bytes, need at least {required_bytes} bytes",
            buf.len()
        )));
    }
    if required_bytes > 0 && buf.device_ptr() == 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op}: buffer '{label}' has null device pointer for {required_bytes} required bytes"
        )));
    }
    Ok(())
}

#[inline]
pub(super) fn validate_strided_cuda_bounds(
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
    let req_bytes = checked_elem_bytes(req_elems, view.dtype.byte_size(), op, label)?;
    ensure_buf_capacity(buf, req_bytes, op, label)
}

#[inline]
pub(super) fn u64_slice_to_le_bytes(vals: &[u64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len().saturating_mul(8));
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

#[inline]
pub(super) fn is_mock_cuda(ctx: &CudaContext) -> bool {
    ctx.device_name().starts_with("Mock CUDA")
}

pub(super) fn cuda_buf_to_cpu_storage(buf: &CudaBuffer) -> FireResult<StorageBuffer> {
    let bytes = buf.read_to_host_bytes()?;
    Ok(StorageBuffer::Cpu(
        crate::cpu_pool().alloc_from_bytes(&bytes)?,
    ))
}

pub(super) fn cuda_view_to_cpu(view: TensorView<'_>) -> FireResult<StorageBuffer> {
    let StorageBuffer::Cuda(buf) = view.buf else {
        return Err(FireError::DeviceMismatch(format!(
            "cuda_view_to_cpu: expected Device::Cuda, got {}",
            view.buf.device()
        )));
    };
    cuda_buf_to_cpu_storage(buf)
}
