//! Wave 10 Group 22 `CudaContext` core & extended kernel launchers, device-to-device/host
//! buffer transfer helpers, and lazy per-ordinal CUDA context registry.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Arc, Mutex, OnceLock};

use fire_types::{DType, FireError, FireResult};

use crate::cuda::kernels::{
    cuda_binary_op_code, cuda_float_dtype_code, cuda_unary_op_code, CUDA_BINARY_SRC,
    CUDA_MATMUL_SRC, CUDA_RMS_NORM_SRC, CUDA_SOFTMAX_SRC, CUDA_UNARY_SRC,
};
use crate::cuda::kernels_wave10::{
    cuda_int_dtype_code, CudaBitwiseOp, CudaMaskedReduceOp, CudaReduceOp, CudaSpecialBinaryOp,
    CudaSpecialUnaryOp, CUDA_BITWISE_INT_SRC, CUDA_CDIST_FWD_SRC,
    CUDA_FAKE_QUANTIZE_PER_TENSOR_SRC, CUDA_INT4_LINEAR_SRC, CUDA_LAYER_NORM_FWD_SRC,
    CUDA_MASKED_REDUCE_SRC, CUDA_NF4_LINEAR_SRC, CUDA_REDUCE_AXIS_SRC, CUDA_SEARCHSORTED_SRC,
    CUDA_SPECIAL_BINARY_SRC, CUDA_SPECIAL_UNARY_SRC,
};
use crate::cuda::kernels_wave13::{cuda_wave13_dtype17_code, CUDA_WAVE13_RENORM_LP_SRC};
use crate::cuda::nvrtc::PtxCacheHit;
use crate::cuda::pool::CudaBuffer;
use crate::cuda::CudaContext;
use crate::{BinaryOp, StorageBuffer, TensorView, UnaryOp};

const BLOCK_1D: u32 = 256;
const TILE_2D: u32 = 16;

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
    mock_cuda_runtime::new_mock_cuda_context(ordinal)
}

/// Alias for [`new_mock_cuda_context`] for test suites constructing mock CUDA contexts.
pub fn create_mock_cuda_context_for_test(ordinal: usize) -> FireResult<Arc<CudaContext>> {
    new_mock_cuda_context(ordinal)
}

/// Returns the cumulative number of kernel and cuBLAS launches executed by the built-in mock CUDA
/// runtime (diagnostic counter for tests).
pub fn mock_cuda_launch_count() -> usize {
    mock_cuda_runtime::launch_count()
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
fn arg_ptr<T>(val: &mut T) -> *mut c_void {
    (val as *mut T).cast::<c_void>()
}

#[inline]
fn checked_u32(val: usize, op: &str, name: &str) -> FireResult<u32> {
    u32::try_from(val)
        .map_err(|_| FireError::InvalidArgument(format!("{op}: {name} ({val}) overflows u32")))
}

#[inline]
fn checked_u64(val: usize, op: &str, name: &str) -> FireResult<u64> {
    u64::try_from(val)
        .map_err(|_| FireError::InvalidArgument(format!("{op}: {name} ({val}) overflows u64")))
}

#[inline]
fn checked_elem_bytes(count: usize, elem_bytes: usize, op: &str, label: &str) -> FireResult<usize> {
    count.checked_mul(elem_bytes).ok_or_else(|| {
        FireError::InvalidArgument(format!(
            "{op}: byte size overflow for {label} ({count} * {elem_bytes})"
        ))
    })
}

#[inline]
fn checked_range_bytes(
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
fn grid_1d(total: usize, block_x: u32, op: &str) -> FireResult<[u32; 3]> {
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
fn grid_2d(cols: u32, rows: u32, batch: u32) -> [u32; 3] {
    [cols.div_ceil(TILE_2D), rows.div_ceil(TILE_2D), batch]
}

impl super::CudaContext {
    #[inline]
    fn ensure_pool(&self, buf: &CudaBuffer, op: &str, label: &str) -> FireResult<()> {
        if !buf.belongs_to_pool(&self.pool) {
            return Err(FireError::DeviceMismatch(format!(
                "{op}: buffer '{label}' (cuda:{}) does not belong to cuda:{}'s pool/context",
                buf.ordinal(),
                self.ordinal
            )));
        }
        Ok(())
    }

    #[inline]
    fn ensure_buf_capacity(
        &self,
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

    /// Copies all logical bytes from `src` to `dst` on this context's pool via `cuMemcpyDtoD_v2`.
    pub fn copy_device_to_device(&self, src: &CudaBuffer, dst: &mut CudaBuffer) -> FireResult<()> {
        self.ensure_pool(src, "copy_device_to_device", "src")?;
        self.ensure_pool(dst, "copy_device_to_device", "dst")?;
        dst.copy_from_device(src)
    }

    /// Copies all logical bytes of `buf` (validated against this context's pool) to host memory.
    pub fn copy_to_host_bytes(&self, buf: &CudaBuffer) -> FireResult<Vec<u8>> {
        self.ensure_pool(buf, "copy_to_host_bytes", "buf")?;
        buf.copy_to_host_bytes()
    }

    /// Overwrites all logical bytes of `buf` (validated against this context's pool) from host bytes.
    pub fn write_from_host_bytes(&self, buf: &mut CudaBuffer, bytes: &[u8]) -> FireResult<()> {
        self.ensure_pool(buf, "write_from_host_bytes", "buf")?;
        buf.write_from_host_bytes(bytes)
    }

    /// Launches `fire_cuda_unary` (float) or `int17_unary_kernel` (integer including
    /// `I16`/`U16`/`U32`/`U64`) over `n` contiguous elements.
    pub fn launch_unary(
        &self,
        x: &CudaBuffer,
        out: &mut CudaBuffer,
        x_offset: usize,
        n: usize,
        op: UnaryOp,
        dtype: DType,
    ) -> FireResult<PtxCacheHit> {
        const OP: &str = "launch_unary";
        self.ensure_pool(x, OP, "x")?;
        self.ensure_pool(out, OP, "out")?;
        let elem_bytes = dtype.byte_size();
        let x_req = checked_range_bytes(x_offset, n, elem_bytes, OP, "x")?;
        let out_req = checked_elem_bytes(n, elem_bytes, OP, "out")?;
        self.ensure_buf_capacity(x, x_req, OP, "x")?;
        self.ensure_buf_capacity(out, out_req, OP, "out")?;
        if dtype.is_integer() {
            if !matches!(
                op,
                UnaryOp::Neg | UnaryOp::Abs | UnaryOp::Sign | UnaryOp::Relu | UnaryOp::Square
            ) {
                return Err(FireError::DTypeMismatch(format!(
                    "{OP}: integer dtype {dtype} does not support unary op {op:?}"
                )));
            }
            if n == 0 {
                return Ok(PtxCacheHit::Memory);
            }
            let grid = grid_1d(n, BLOCK_1D, OP)?;
            let mut x_ptr = x.device_ptr();
            let mut out_ptr = out.device_ptr();
            let mut x_off = checked_u64(x_offset, OP, "x_offset")?;
            let mut n_u64 = checked_u64(n, OP, "n")?;
            let mut op_code = cuda_unary_op_code(op);
            let mut dt17 = cuda_wave13_dtype17_code(dtype);
            let mut args = [
                arg_ptr(&mut x_ptr),
                arg_ptr(&mut out_ptr),
                arg_ptr(&mut x_off),
                arg_ptr(&mut n_u64),
                arg_ptr(&mut op_code),
                arg_ptr(&mut dt17),
            ];
            // SAFETY: All device pointers belong to `self.pool` with checked capacities and
            // `args` matches `int17_unary_kernel` in `CUDA_WAVE13_RENORM_LP_SRC`.
            return unsafe {
                self.launch_cached_kernel(
                    "int17_unary_kernel",
                    CUDA_WAVE13_RENORM_LP_SRC,
                    &[],
                    grid,
                    [BLOCK_1D, 1, 1],
                    0,
                    &mut args,
                )
            };
        }
        let mut dtype_code = cuda_float_dtype_code(dtype)?;
        if n == 0 {
            return Ok(PtxCacheHit::Memory);
        }

        let grid = grid_1d(n, BLOCK_1D, OP)?;
        let mut x_ptr = x.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut x_off = checked_u64(x_offset, OP, "x_offset")?;
        let mut n_u64 = checked_u64(n, OP, "n")?;
        let mut op_code = cuda_unary_op_code(op);
        let mut args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut op_code),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: All device pointers belong to `self.pool` with checked capacities and `args`
        // matches `fire_cuda_unary(x, out, x_offset, n, op_code, dtype_code)` ABI exactly.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_unary",
                CUDA_UNARY_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )
        }
    }

    /// Launches `fire_cuda_binary_dense` (float) or `int17_binary_kernel` (integer including
    /// `I16`/`U16`/`U32`/`U64`) over `n` contiguous elements.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_binary_dense(
        &self,
        a: &CudaBuffer,
        b: &CudaBuffer,
        out: &mut CudaBuffer,
        a_offset: usize,
        b_offset: usize,
        n: usize,
        op: BinaryOp,
        dtype: DType,
    ) -> FireResult<PtxCacheHit> {
        const OP: &str = "launch_binary_dense";
        self.ensure_pool(a, OP, "a")?;
        self.ensure_pool(b, OP, "b")?;
        self.ensure_pool(out, OP, "out")?;
        let elem_bytes = dtype.byte_size();
        self.ensure_buf_capacity(
            a,
            checked_range_bytes(a_offset, n, elem_bytes, OP, "a")?,
            OP,
            "a",
        )?;
        self.ensure_buf_capacity(
            b,
            checked_range_bytes(b_offset, n, elem_bytes, OP, "b")?,
            OP,
            "b",
        )?;
        self.ensure_buf_capacity(
            out,
            checked_elem_bytes(n, elem_bytes, OP, "out")?,
            OP,
            "out",
        )?;
        if dtype.is_integer() {
            if n == 0 {
                return Ok(PtxCacheHit::Memory);
            }
            let grid = grid_1d(n, BLOCK_1D, OP)?;
            let mut a_ptr = a.device_ptr();
            let mut b_ptr = b.device_ptr();
            let mut out_ptr = out.device_ptr();
            let mut a_off = checked_u64(a_offset, OP, "a_offset")?;
            let mut b_off = checked_u64(b_offset, OP, "b_offset")?;
            let mut n_u64 = checked_u64(n, OP, "n")?;
            let mut op_code = cuda_binary_op_code(op);
            let mut dt17 = cuda_wave13_dtype17_code(dtype);
            let mut args = [
                arg_ptr(&mut a_ptr),
                arg_ptr(&mut b_ptr),
                arg_ptr(&mut out_ptr),
                arg_ptr(&mut a_off),
                arg_ptr(&mut b_off),
                arg_ptr(&mut n_u64),
                arg_ptr(&mut op_code),
                arg_ptr(&mut dt17),
            ];
            // SAFETY: All buffers belong to `self.pool` with checked capacities and `args`
            // matches `int17_binary_kernel` in `CUDA_WAVE13_RENORM_LP_SRC`.
            return unsafe {
                self.launch_cached_kernel(
                    "int17_binary_kernel",
                    CUDA_WAVE13_RENORM_LP_SRC,
                    &[],
                    grid,
                    [BLOCK_1D, 1, 1],
                    0,
                    &mut args,
                )
            };
        }
        let mut dtype_code = cuda_float_dtype_code(dtype)?;
        if n == 0 {
            return Ok(PtxCacheHit::Memory);
        }

        let grid = grid_1d(n, BLOCK_1D, OP)?;
        let mut a_ptr = a.device_ptr();
        let mut b_ptr = b.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut a_off = checked_u64(a_offset, OP, "a_offset")?;
        let mut b_off = checked_u64(b_offset, OP, "b_offset")?;
        let mut n_u64 = checked_u64(n, OP, "n")?;
        let mut op_code = cuda_binary_op_code(op);
        let mut args = [
            arg_ptr(&mut a_ptr),
            arg_ptr(&mut b_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut a_off),
            arg_ptr(&mut b_off),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut op_code),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: All buffers belong to `self.pool` with checked capacities and `args` matches
        // `fire_cuda_binary_dense(a, b, out, a_off, b_off, n, op_code, dtype_code)` ABI exactly.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_binary_dense",
                CUDA_BINARY_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )
        }
    }

    /// Launches `fire_cuda_matmul_tiled` for batched row-major `C [batch, m, n] = A [batch, m, k] @ B [batch, k, n]`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_matmul_tiled(
        &self,
        a: &CudaBuffer,
        b: &CudaBuffer,
        c: &mut CudaBuffer,
        a_offset: usize,
        b_offset: usize,
        batch: usize,
        m: usize,
        k: usize,
        n: usize,
        dtype: DType,
    ) -> FireResult<PtxCacheHit> {
        const OP: &str = "launch_matmul_tiled";
        self.ensure_pool(a, OP, "a")?;
        self.ensure_pool(b, OP, "b")?;
        self.ensure_pool(c, OP, "c")?;
        let mut dtype_code = cuda_float_dtype_code(dtype)?;
        let elem_bytes = dtype.byte_size();

        let a_elems = batch
            .checked_mul(m)
            .and_then(|v| v.checked_mul(k))
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: A element count overflow")))?;
        let b_elems = batch
            .checked_mul(k)
            .and_then(|v| v.checked_mul(n))
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: B element count overflow")))?;
        let c_elems = batch
            .checked_mul(m)
            .and_then(|v| v.checked_mul(n))
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: C element count overflow")))?;

        self.ensure_buf_capacity(
            a,
            checked_range_bytes(a_offset, a_elems, elem_bytes, OP, "a")?,
            OP,
            "a",
        )?;
        self.ensure_buf_capacity(
            b,
            checked_range_bytes(b_offset, b_elems, elem_bytes, OP, "b")?,
            OP,
            "b",
        )?;
        self.ensure_buf_capacity(
            c,
            checked_elem_bytes(c_elems, elem_bytes, OP, "c")?,
            OP,
            "c",
        )?;
        if batch == 0 || m == 0 || n == 0 {
            return Ok(PtxCacheHit::Memory);
        }

        let mut batch_u32 = checked_u32(batch, OP, "batch")?;
        let mut m_u32 = checked_u32(m, OP, "m")?;
        let mut k_u32 = checked_u32(k, OP, "k")?;
        let mut n_u32 = checked_u32(n, OP, "n")?;
        let grid = grid_2d(n_u32, m_u32, batch_u32);

        let mut a_ptr = a.device_ptr();
        let mut b_ptr = b.device_ptr();
        let mut c_ptr = c.device_ptr();
        let mut a_off = checked_u64(a_offset, OP, "a_offset")?;
        let mut b_off = checked_u64(b_offset, OP, "b_offset")?;
        let mut args = [
            arg_ptr(&mut a_ptr),
            arg_ptr(&mut b_ptr),
            arg_ptr(&mut c_ptr),
            arg_ptr(&mut a_off),
            arg_ptr(&mut b_off),
            arg_ptr(&mut batch_u32),
            arg_ptr(&mut m_u32),
            arg_ptr(&mut k_u32),
            arg_ptr(&mut n_u32),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: All buffers belong to `self.pool` with checked capacities and `args` matches
        // `fire_cuda_matmul_tiled(a, b, c, a_off, b_off, batch, m, k, n, dtype_code)` ABI exactly.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_matmul_tiled",
                CUDA_MATMUL_SRC,
                &[],
                grid,
                [TILE_2D, TILE_2D, 1],
                0,
                &mut args,
            )
        }
    }

    /// Launches `fire_cuda_softmax` (or `log_softmax` when `log_mode == true`) along `axis`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_softmax(
        &self,
        x: &CudaBuffer,
        out: &mut CudaBuffer,
        x_offset: usize,
        outer: usize,
        axis: usize,
        inner: usize,
        log_mode: bool,
        dtype: DType,
    ) -> FireResult<PtxCacheHit> {
        const OP: &str = "launch_softmax";
        self.ensure_pool(x, OP, "x")?;
        self.ensure_pool(out, OP, "out")?;
        let mut dtype_code = cuda_float_dtype_code(dtype)?;
        let elem_bytes = dtype.byte_size();

        let total_slices = outer
            .checked_mul(inner)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: outer*inner overflow")))?;
        let total_elems = total_slices
            .checked_mul(axis)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: element count overflow")))?;

        self.ensure_buf_capacity(
            x,
            checked_range_bytes(x_offset, total_elems, elem_bytes, OP, "x")?,
            OP,
            "x",
        )?;
        self.ensure_buf_capacity(
            out,
            checked_elem_bytes(total_elems, elem_bytes, OP, "out")?,
            OP,
            "out",
        )?;
        if total_elems == 0 {
            return Ok(PtxCacheHit::Memory);
        }

        let grid = grid_1d(total_slices, BLOCK_1D, OP)?;
        let mut x_ptr = x.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut x_off = checked_u64(x_offset, OP, "x_offset")?;
        let mut outer_u64 = checked_u64(outer, OP, "outer")?;
        let mut axis_u64 = checked_u64(axis, OP, "axis")?;
        let mut inner_u64 = checked_u64(inner, OP, "inner")?;
        let mut log_i32: i32 = i32::from(log_mode);
        let mut args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut outer_u64),
            arg_ptr(&mut axis_u64),
            arg_ptr(&mut inner_u64),
            arg_ptr(&mut log_i32),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: Buffers belong to `self.pool` with verified byte ranges and `args` matches
        // `fire_cuda_softmax(x, out, x_off, outer, axis, inner, log_mode, dtype_code)` ABI exactly.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_softmax",
                CUDA_SOFTMAX_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )
        }
    }

    /// Launches `fire_cuda_rms_norm` over `[rows, dim]` with optional affine weight.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_rms_norm(
        &self,
        x: &CudaBuffer,
        weight: Option<&CudaBuffer>,
        out: &mut CudaBuffer,
        x_offset: usize,
        w_offset: usize,
        rows: usize,
        dim: usize,
        eps: f32,
        dtype: DType,
    ) -> FireResult<PtxCacheHit> {
        const OP: &str = "launch_rms_norm";
        self.ensure_pool(x, OP, "x")?;
        if let Some(w) = weight {
            self.ensure_pool(w, OP, "weight")?;
        }
        self.ensure_pool(out, OP, "out")?;
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: eps must be finite and non-negative, got {eps}"
            )));
        }
        let mut dtype_code = cuda_float_dtype_code(dtype)?;
        let elem_bytes = dtype.byte_size();
        let total = rows
            .checked_mul(dim)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: rows*dim overflow")))?;

        self.ensure_buf_capacity(
            x,
            checked_range_bytes(x_offset, total, elem_bytes, OP, "x")?,
            OP,
            "x",
        )?;
        if let Some(w) = weight {
            self.ensure_buf_capacity(
                w,
                checked_range_bytes(w_offset, dim, elem_bytes, OP, "weight")?,
                OP,
                "weight",
            )?;
        }
        self.ensure_buf_capacity(
            out,
            checked_elem_bytes(total, elem_bytes, OP, "out")?,
            OP,
            "out",
        )?;
        if total == 0 {
            return Ok(PtxCacheHit::Memory);
        }

        let grid = [checked_u32(rows.clamp(1, 65_535), OP, "grid_x")?, 1, 1];
        let mut x_ptr = x.device_ptr();
        let mut w_ptr = weight.map_or(0u64, CudaBuffer::device_ptr);
        let mut out_ptr = out.device_ptr();
        let mut x_off = checked_u64(x_offset, OP, "x_offset")?;
        let mut w_off = checked_u64(w_offset, OP, "w_offset")?;
        let mut rows_u64 = checked_u64(rows, OP, "rows")?;
        let mut dim_u64 = checked_u64(dim, OP, "dim")?;
        let mut eps_val = eps;
        let mut has_weight: i32 = i32::from(weight.is_some());
        let mut args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut w_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut w_off),
            arg_ptr(&mut rows_u64),
            arg_ptr(&mut dim_u64),
            arg_ptr(&mut eps_val),
            arg_ptr(&mut has_weight),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: Buffers belong to `self.pool` with verified capacities; `w_ptr` is only
        // dereferenced when `has_weight != 0`; `args` matches `fire_cuda_rms_norm` ABI exactly.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_rms_norm",
                CUDA_RMS_NORM_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )
        }
    }

    /// Launches `fire_cuda_layer_norm_fwd` over `[rows, dim]` with optional weight, bias, and saved F32 stats.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_layer_norm(
        &self,
        x: &CudaBuffer,
        weight: Option<&CudaBuffer>,
        bias: Option<&CudaBuffer>,
        out: &mut CudaBuffer,
        mean_out: Option<&mut CudaBuffer>,
        rstd_out: Option<&mut CudaBuffer>,
        x_offset: usize,
        w_offset: usize,
        b_offset: usize,
        rows: usize,
        dim: usize,
        eps: f32,
        dtype: DType,
    ) -> FireResult<PtxCacheHit> {
        const OP: &str = "launch_layer_norm";
        self.ensure_pool(x, OP, "x")?;
        if let Some(w) = weight {
            self.ensure_pool(w, OP, "weight")?;
        }
        if let Some(b) = bias {
            self.ensure_pool(b, OP, "bias")?;
        }
        self.ensure_pool(out, OP, "out")?;
        if mean_out.is_some() != rstd_out.is_some() {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: mean_out and rstd_out must either both be Some or both be None"
            )));
        }
        if let Some(m) = mean_out.as_deref() {
            self.ensure_pool(m, OP, "mean_out")?;
        }
        if let Some(r) = rstd_out.as_deref() {
            self.ensure_pool(r, OP, "rstd_out")?;
        }
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: eps must be finite and non-negative, got {eps}"
            )));
        }

        let mut dtype_code = cuda_float_dtype_code(dtype)?;
        let elem_bytes = dtype.byte_size();
        let total = rows
            .checked_mul(dim)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: rows*dim overflow")))?;

        self.ensure_buf_capacity(
            x,
            checked_range_bytes(x_offset, total, elem_bytes, OP, "x")?,
            OP,
            "x",
        )?;
        if let Some(w) = weight {
            self.ensure_buf_capacity(
                w,
                checked_range_bytes(w_offset, dim, elem_bytes, OP, "weight")?,
                OP,
                "weight",
            )?;
        }
        if let Some(b) = bias {
            self.ensure_buf_capacity(
                b,
                checked_range_bytes(b_offset, dim, elem_bytes, OP, "bias")?,
                OP,
                "bias",
            )?;
        }
        self.ensure_buf_capacity(
            out,
            checked_elem_bytes(total, elem_bytes, OP, "out")?,
            OP,
            "out",
        )?;
        let stats_bytes = checked_elem_bytes(rows, std::mem::size_of::<f32>(), OP, "stats")?;
        if let Some(m) = mean_out.as_deref() {
            self.ensure_buf_capacity(m, stats_bytes, OP, "mean_out")?;
        }
        if let Some(r) = rstd_out.as_deref() {
            self.ensure_buf_capacity(r, stats_bytes, OP, "rstd_out")?;
        }
        if total == 0 {
            return Ok(PtxCacheHit::Memory);
        }

        let grid = grid_1d(rows, BLOCK_1D, OP)?;
        let mut x_ptr = x.device_ptr();
        let mut w_ptr = weight.map_or(0u64, CudaBuffer::device_ptr);
        let mut b_ptr = bias.map_or(0u64, CudaBuffer::device_ptr);
        let mut out_ptr = out.device_ptr();
        let mut mean_ptr = mean_out.as_deref().map_or(0u64, CudaBuffer::device_ptr);
        let mut rstd_ptr = rstd_out.as_deref().map_or(0u64, CudaBuffer::device_ptr);
        let mut x_off = checked_u64(x_offset, OP, "x_offset")?;
        let mut w_off = checked_u64(w_offset, OP, "w_offset")?;
        let mut b_off = checked_u64(b_offset, OP, "b_offset")?;
        let mut rows_u64 = checked_u64(rows, OP, "rows")?;
        let mut dim_u64 = checked_u64(dim, OP, "dim")?;
        let mut eps_val = eps;
        let mut has_weight: i32 = i32::from(weight.is_some());
        let mut has_bias: i32 = i32::from(bias.is_some());
        let mut save_stats: i32 = i32::from(mean_out.is_some());
        let mut args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut w_ptr),
            arg_ptr(&mut b_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut mean_ptr),
            arg_ptr(&mut rstd_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut w_off),
            arg_ptr(&mut b_off),
            arg_ptr(&mut rows_u64),
            arg_ptr(&mut dim_u64),
            arg_ptr(&mut eps_val),
            arg_ptr(&mut has_weight),
            arg_ptr(&mut has_bias),
            arg_ptr(&mut save_stats),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: All non-null buffers belong to `self.pool` with checked capacities; optional
        // pointers are guarded by `has_weight`/`has_bias`/`save_stats`; ABI matches `fire_cuda_layer_norm_fwd`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_layer_norm_fwd",
                CUDA_LAYER_NORM_FWD_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )
        }
    }

    /// Launches an axis reduction, optionally squaring each input for `SumSquares`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_reduce_axis(
        &self,
        x: &CudaBuffer,
        out: &mut CudaBuffer,
        x_offset: usize,
        outer: usize,
        axis: usize,
        inner: usize,
        op: CudaReduceOp,
        dtype: DType,
    ) -> FireResult<PtxCacheHit> {
        const OP: &str = "launch_reduce_axis";
        self.ensure_pool(x, OP, "x")?;
        self.ensure_pool(out, OP, "out")?;
        let mut dtype_code = cuda_float_dtype_code(dtype)?;
        let elem_bytes = dtype.byte_size();

        let total_slices = outer
            .checked_mul(inner)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: outer*inner overflow")))?;
        let in_elems = total_slices.checked_mul(axis).ok_or_else(|| {
            FireError::InvalidArgument(format!("{OP}: input element count overflow"))
        })?;

        if in_elems > 0 {
            self.ensure_buf_capacity(
                x,
                checked_range_bytes(x_offset, in_elems, elem_bytes, OP, "x")?,
                OP,
                "x",
            )?;
        }
        self.ensure_buf_capacity(
            out,
            checked_elem_bytes(total_slices, elem_bytes, OP, "out")?,
            OP,
            "out",
        )?;
        if total_slices == 0 {
            return Ok(PtxCacheHit::Memory);
        }

        if axis >= 64 && op != CudaReduceOp::Var {
            return self
                .launch_reduce_axis_parallel_p2(x, out, x_offset, outer, axis, inner, op, dtype);
        }

        let grid = grid_1d(total_slices, BLOCK_1D, OP)?;
        let mut x_ptr = x.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut x_off = checked_u64(x_offset, OP, "x_offset")?;
        let mut outer_u64 = checked_u64(outer, OP, "outer")?;
        let mut axis_u64 = checked_u64(axis, OP, "axis")?;
        let mut inner_u64 = checked_u64(inner, OP, "inner")?;
        let mut op_code = op.code();
        let mut args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut outer_u64),
            arg_ptr(&mut axis_u64),
            arg_ptr(&mut inner_u64),
            arg_ptr(&mut op_code),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: Buffers belong to `self.pool` with checked capacities; `axis == 0` never reads `x`;
        // `args` matches `fire_cuda_reduce_axis` ABI exactly.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_reduce_axis",
                CUDA_REDUCE_AXIS_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )
        }
    }

    /// Launches `fire_cuda_int4_linear` for packed group-quantized INT4 weights (`U8`, 2 nibbles/byte).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_int4_linear(
        &self,
        x: &CudaBuffer,
        w_packed: &CudaBuffer,
        scales: &CudaBuffer,
        zeros: Option<&CudaBuffer>,
        bias: Option<&CudaBuffer>,
        out: &mut CudaBuffer,
        x_offset: usize,
        w_offset: usize,
        s_offset: usize,
        z_offset: usize,
        b_offset: usize,
        m: usize,
        out_features: usize,
        in_features: usize,
        group_size: usize,
        dtype: DType,
    ) -> FireResult<PtxCacheHit> {
        const OP: &str = "launch_int4_linear";
        self.ensure_pool(x, OP, "x")?;
        self.ensure_pool(w_packed, OP, "w_packed")?;
        self.ensure_pool(scales, OP, "scales")?;
        if let Some(z) = zeros {
            self.ensure_pool(z, OP, "zeros")?;
        }
        if let Some(b) = bias {
            self.ensure_pool(b, OP, "bias")?;
        }
        self.ensure_pool(out, OP, "out")?;

        if group_size == 0 || in_features == 0 || !in_features.is_multiple_of(group_size) {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: invalid INT4 dimensions in_features={in_features}, group_size={group_size}"
            )));
        }

        let mut dtype_code = cuda_float_dtype_code(dtype)?;
        let elem_bytes = dtype.byte_size();
        let packed_cols = in_features.div_ceil(2);
        let num_groups = in_features / group_size;

        let x_elems = m
            .checked_mul(in_features)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: x element count overflow")))?;
        let w_elems = out_features
            .checked_mul(packed_cols)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: w_packed size overflow")))?;
        let sg_elems = out_features.checked_mul(num_groups).ok_or_else(|| {
            FireError::InvalidArgument(format!("{OP}: scales/zeros size overflow"))
        })?;
        let out_elems = m
            .checked_mul(out_features)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: out size overflow")))?;

        self.ensure_buf_capacity(
            x,
            checked_range_bytes(x_offset, x_elems, elem_bytes, OP, "x")?,
            OP,
            "x",
        )?;
        self.ensure_buf_capacity(
            w_packed,
            checked_range_bytes(w_offset, w_elems, 1, OP, "w_packed")?,
            OP,
            "w_packed",
        )?;
        self.ensure_buf_capacity(
            scales,
            checked_range_bytes(s_offset, sg_elems, std::mem::size_of::<f32>(), OP, "scales")?,
            OP,
            "scales",
        )?;
        if let Some(z) = zeros {
            self.ensure_buf_capacity(
                z,
                checked_range_bytes(z_offset, sg_elems, 1, OP, "zeros")?,
                OP,
                "zeros",
            )?;
        }
        if let Some(b) = bias {
            self.ensure_buf_capacity(
                b,
                checked_range_bytes(b_offset, out_features, elem_bytes, OP, "bias")?,
                OP,
                "bias",
            )?;
        }
        self.ensure_buf_capacity(
            out,
            checked_elem_bytes(out_elems, elem_bytes, OP, "out")?,
            OP,
            "out",
        )?;

        if m == 0 || out_features == 0 {
            return Ok(PtxCacheHit::Memory);
        }

        let mut m_u32 = checked_u32(m, OP, "m")?;
        let mut out_u32 = checked_u32(out_features, OP, "out_features")?;
        let mut in_u32 = checked_u32(in_features, OP, "in_features")?;
        let mut packed_u32 = checked_u32(packed_cols, OP, "packed_cols")?;
        let mut group_u32 = checked_u32(group_size, OP, "group_size")?;
        let mut num_groups_u32 = checked_u32(num_groups, OP, "num_groups")?;
        let grid = grid_2d(out_u32, m_u32, 1);

        let mut x_ptr = x.device_ptr();
        let mut w_ptr = w_packed.device_ptr();
        let mut s_ptr = scales.device_ptr();
        let mut z_ptr = zeros.map_or(0u64, CudaBuffer::device_ptr);
        let mut b_ptr = bias.map_or(0u64, CudaBuffer::device_ptr);
        let mut out_ptr = out.device_ptr();
        let mut x_off = checked_u64(x_offset, OP, "x_offset")?;
        let mut w_off = checked_u64(w_offset, OP, "w_offset")?;
        let mut s_off = checked_u64(s_offset, OP, "s_offset")?;
        let mut z_off = checked_u64(z_offset, OP, "z_offset")?;
        let mut b_off = checked_u64(b_offset, OP, "b_offset")?;
        let mut has_zeros: i32 = i32::from(zeros.is_some());
        let mut has_bias: i32 = i32::from(bias.is_some());
        let mut args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut w_ptr),
            arg_ptr(&mut s_ptr),
            arg_ptr(&mut z_ptr),
            arg_ptr(&mut b_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut w_off),
            arg_ptr(&mut s_off),
            arg_ptr(&mut z_off),
            arg_ptr(&mut b_off),
            arg_ptr(&mut m_u32),
            arg_ptr(&mut out_u32),
            arg_ptr(&mut in_u32),
            arg_ptr(&mut packed_u32),
            arg_ptr(&mut group_u32),
            arg_ptr(&mut num_groups_u32),
            arg_ptr(&mut has_zeros),
            arg_ptr(&mut has_bias),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: All non-null buffers belong to `self.pool` with checked capacities; optional
        // pointers are guarded by `has_zeros`/`has_bias`; `args` matches `fire_cuda_int4_linear`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_int4_linear",
                CUDA_INT4_LINEAR_SRC,
                &[],
                grid,
                [TILE_2D, TILE_2D, 1],
                0,
                &mut args,
            )
        }
    }

    /// Launches `fire_cuda_nf4_linear` for QLoRA NF4 packed weights with optional double quantization.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_nf4_linear(
        &self,
        x: &CudaBuffer,
        w_packed: &CudaBuffer,
        absmax: &CudaBuffer,
        dq_scales: Option<&CudaBuffer>,
        bias: Option<&CudaBuffer>,
        out: &mut CudaBuffer,
        x_offset: usize,
        w_offset: usize,
        abs_offset: usize,
        dq_offset: usize,
        b_offset: usize,
        m: usize,
        out_features: usize,
        in_features: usize,
        block_size: usize,
        dq_block_size: usize,
        dtype: DType,
    ) -> FireResult<PtxCacheHit> {
        const OP: &str = "launch_nf4_linear";
        self.ensure_pool(x, OP, "x")?;
        self.ensure_pool(w_packed, OP, "w_packed")?;
        self.ensure_pool(absmax, OP, "absmax")?;
        if let Some(dq) = dq_scales {
            self.ensure_pool(dq, OP, "dq_scales")?;
        }
        if let Some(b) = bias {
            self.ensure_pool(b, OP, "bias")?;
        }
        self.ensure_pool(out, OP, "out")?;

        if block_size == 0 || in_features == 0 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: invalid NF4 dimensions in_features={in_features}, block_size={block_size}"
            )));
        }
        if dq_scales.is_some() && dq_block_size == 0 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: dq_block_size must be non-zero when dq_scales is provided"
            )));
        }

        let mut dtype_code = cuda_float_dtype_code(dtype)?;
        let elem_bytes = dtype.byte_size();
        let total_weights = out_features.checked_mul(in_features).ok_or_else(|| {
            FireError::InvalidArgument(format!("{OP}: weight element count overflow"))
        })?;
        let packed_bytes = total_weights.div_ceil(2);
        let num_blocks = total_weights.div_ceil(block_size);

        let x_elems = m
            .checked_mul(in_features)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: x element count overflow")))?;
        let out_elems = m.checked_mul(out_features).ok_or_else(|| {
            FireError::InvalidArgument(format!("{OP}: out element count overflow"))
        })?;

        self.ensure_buf_capacity(
            x,
            checked_range_bytes(x_offset, x_elems, elem_bytes, OP, "x")?,
            OP,
            "x",
        )?;
        self.ensure_buf_capacity(
            w_packed,
            checked_range_bytes(w_offset, packed_bytes, 1, OP, "w_packed")?,
            OP,
            "w_packed",
        )?;
        let abs_elem_bytes = if dq_scales.is_some() {
            1
        } else {
            std::mem::size_of::<f32>()
        };
        self.ensure_buf_capacity(
            absmax,
            checked_range_bytes(abs_offset, num_blocks, abs_elem_bytes, OP, "absmax")?,
            OP,
            "absmax",
        )?;
        if let Some(dq) = dq_scales {
            let num_dq = num_blocks.div_ceil(dq_block_size);
            self.ensure_buf_capacity(
                dq,
                checked_range_bytes(
                    dq_offset,
                    num_dq,
                    std::mem::size_of::<f32>(),
                    OP,
                    "dq_scales",
                )?,
                OP,
                "dq_scales",
            )?;
        }
        if let Some(b) = bias {
            self.ensure_buf_capacity(
                b,
                checked_range_bytes(b_offset, out_features, elem_bytes, OP, "bias")?,
                OP,
                "bias",
            )?;
        }
        self.ensure_buf_capacity(
            out,
            checked_elem_bytes(out_elems, elem_bytes, OP, "out")?,
            OP,
            "out",
        )?;

        if m == 0 || out_features == 0 {
            return Ok(PtxCacheHit::Memory);
        }

        let mut m_u32 = checked_u32(m, OP, "m")?;
        let mut out_u32 = checked_u32(out_features, OP, "out_features")?;
        let mut in_u32 = checked_u32(in_features, OP, "in_features")?;
        let grid = grid_2d(out_u32, m_u32, 1);

        let mut x_ptr = x.device_ptr();
        let mut w_ptr = w_packed.device_ptr();
        let mut abs_ptr = absmax.device_ptr();
        let mut dq_ptr = dq_scales.map_or(0u64, CudaBuffer::device_ptr);
        let mut b_ptr = bias.map_or(0u64, CudaBuffer::device_ptr);
        let mut out_ptr = out.device_ptr();
        let mut x_off = checked_u64(x_offset, OP, "x_offset")?;
        let mut w_off = checked_u64(w_offset, OP, "w_offset")?;
        let mut abs_off = checked_u64(abs_offset, OP, "abs_offset")?;
        let mut dq_off = checked_u64(dq_offset, OP, "dq_offset")?;
        let mut b_off = checked_u64(b_offset, OP, "b_offset")?;
        let mut blk_u64 = checked_u64(block_size, OP, "block_size")?;
        let mut dq_blk_u64 = checked_u64(dq_block_size, OP, "dq_block_size")?;
        let mut has_dq: i32 = i32::from(dq_scales.is_some());
        let mut has_bias: i32 = i32::from(bias.is_some());
        let mut args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut w_ptr),
            arg_ptr(&mut abs_ptr),
            arg_ptr(&mut dq_ptr),
            arg_ptr(&mut b_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut w_off),
            arg_ptr(&mut abs_off),
            arg_ptr(&mut dq_off),
            arg_ptr(&mut b_off),
            arg_ptr(&mut m_u32),
            arg_ptr(&mut out_u32),
            arg_ptr(&mut in_u32),
            arg_ptr(&mut blk_u64),
            arg_ptr(&mut dq_blk_u64),
            arg_ptr(&mut has_dq),
            arg_ptr(&mut has_bias),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: All non-null buffers belong to `self.pool` with verified byte ranges; optional
        // pointers are guarded by `has_dq`/`has_bias`; `args` matches `fire_cuda_nf4_linear` ABI.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_nf4_linear",
                CUDA_NF4_LINEAR_SRC,
                &[],
                grid,
                [TILE_2D, TILE_2D, 1],
                0,
                &mut args,
            )
        }
    }

    /// Launches `fire_cuda_fake_quantize_per_tensor` with optional STE clamp mask (`U8`).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_fake_quantize_per_tensor(
        &self,
        x: &CudaBuffer,
        out: &mut CudaBuffer,
        mask_out: Option<&mut CudaBuffer>,
        x_offset: usize,
        n: usize,
        scale: f32,
        zero_point: i32,
        quant_min: i32,
        quant_max: i32,
        dtype: DType,
    ) -> FireResult<PtxCacheHit> {
        const OP: &str = "launch_fake_quantize_per_tensor";
        self.ensure_pool(x, OP, "x")?;
        self.ensure_pool(out, OP, "out")?;
        if let Some(m) = mask_out.as_deref() {
            self.ensure_pool(m, OP, "mask_out")?;
        }
        if !scale.is_finite() || scale <= 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: scale must be finite and positive, got {scale}"
            )));
        }
        if quant_min > quant_max {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: quant_min ({quant_min}) must be <= quant_max ({quant_max})"
            )));
        }

        let mut dtype_code = cuda_float_dtype_code(dtype)?;
        let elem_bytes = dtype.byte_size();
        self.ensure_buf_capacity(
            x,
            checked_range_bytes(x_offset, n, elem_bytes, OP, "x")?,
            OP,
            "x",
        )?;
        self.ensure_buf_capacity(
            out,
            checked_elem_bytes(n, elem_bytes, OP, "out")?,
            OP,
            "out",
        )?;
        if let Some(m) = mask_out.as_deref() {
            self.ensure_buf_capacity(m, n, OP, "mask_out")?;
        }
        if n == 0 {
            return Ok(PtxCacheHit::Memory);
        }

        let grid = grid_1d(n, BLOCK_1D, OP)?;
        let mut x_ptr = x.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut mask_ptr = mask_out.as_deref().map_or(0u64, CudaBuffer::device_ptr);
        let mut x_off = checked_u64(x_offset, OP, "x_offset")?;
        let mut n_u64 = checked_u64(n, OP, "n")?;
        let mut scale_val = scale;
        let mut zp_val = zero_point;
        let mut qmin_val = quant_min;
        let mut qmax_val = quant_max;
        let mut write_mask: i32 = i32::from(mask_out.is_some());
        let mut args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut mask_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut scale_val),
            arg_ptr(&mut zp_val),
            arg_ptr(&mut qmin_val),
            arg_ptr(&mut qmax_val),
            arg_ptr(&mut write_mask),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: All non-null buffers belong to `self.pool` with verified capacities; `mask_ptr`
        // is only written when `write_mask != 0`; `args` matches `fire_cuda_fake_quantize_per_tensor`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_fake_quantize_per_tensor",
                CUDA_FAKE_QUANTIZE_PER_TENSOR_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )
        }
    }

    /// Launches `fire_cuda_cdist_fwd` computing batched pairwise Lp distances `[batch, n1, n2]`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_cdist(
        &self,
        x1: &CudaBuffer,
        x2: &CudaBuffer,
        out: &mut CudaBuffer,
        x1_offset: usize,
        x2_offset: usize,
        batch: usize,
        n1: usize,
        n2: usize,
        d: usize,
        p: f32,
        dtype: DType,
    ) -> FireResult<PtxCacheHit> {
        const OP: &str = "launch_cdist";
        self.ensure_pool(x1, OP, "x1")?;
        self.ensure_pool(x2, OP, "x2")?;
        self.ensure_pool(out, OP, "out")?;
        if p.is_nan() || p < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: Lp norm p must be non-negative (or +inf), got {p}"
            )));
        }

        let mut dtype_code = cuda_float_dtype_code(dtype)?;
        let elem_bytes = dtype.byte_size();
        let x1_elems = batch
            .checked_mul(n1)
            .and_then(|v| v.checked_mul(d))
            .ok_or_else(|| {
                FireError::InvalidArgument(format!("{OP}: x1 element count overflow"))
            })?;
        let x2_elems = batch
            .checked_mul(n2)
            .and_then(|v| v.checked_mul(d))
            .ok_or_else(|| {
                FireError::InvalidArgument(format!("{OP}: x2 element count overflow"))
            })?;
        let out_elems = batch
            .checked_mul(n1)
            .and_then(|v| v.checked_mul(n2))
            .ok_or_else(|| {
                FireError::InvalidArgument(format!("{OP}: out element count overflow"))
            })?;

        self.ensure_buf_capacity(
            x1,
            checked_range_bytes(x1_offset, x1_elems, elem_bytes, OP, "x1")?,
            OP,
            "x1",
        )?;
        self.ensure_buf_capacity(
            x2,
            checked_range_bytes(x2_offset, x2_elems, elem_bytes, OP, "x2")?,
            OP,
            "x2",
        )?;
        self.ensure_buf_capacity(
            out,
            checked_elem_bytes(out_elems, elem_bytes, OP, "out")?,
            OP,
            "out",
        )?;
        if out_elems == 0 {
            return Ok(PtxCacheHit::Memory);
        }

        let mut batch_u32 = checked_u32(batch, OP, "batch")?;
        let mut n1_u32 = checked_u32(n1, OP, "n1")?;
        let mut n2_u32 = checked_u32(n2, OP, "n2")?;
        let mut d_u32 = checked_u32(d, OP, "d")?;
        let grid = grid_2d(n2_u32, n1_u32, batch_u32);

        let mut x1_ptr = x1.device_ptr();
        let mut x2_ptr = x2.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut x1_off = checked_u64(x1_offset, OP, "x1_offset")?;
        let mut x2_off = checked_u64(x2_offset, OP, "x2_offset")?;
        let mut p_val = p;
        let mut args = [
            arg_ptr(&mut x1_ptr),
            arg_ptr(&mut x2_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut x1_off),
            arg_ptr(&mut x2_off),
            arg_ptr(&mut batch_u32),
            arg_ptr(&mut n1_u32),
            arg_ptr(&mut n2_u32),
            arg_ptr(&mut d_u32),
            arg_ptr(&mut p_val),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: Buffers belong to `self.pool` with checked capacities and `args` matches
        // `fire_cuda_cdist_fwd(x1, x2, out, x1_off, x2_off, batch, n1, n2, d, p, dtype_code)`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_cdist_fwd",
                CUDA_CDIST_FWD_SRC,
                &[],
                grid,
                [TILE_2D, TILE_2D, 1],
                0,
                &mut args,
            )
        }
    }

    /// Launches `fire_cuda_special_unary` over `n` floating-point elements.
    ///
    /// For [`CudaSpecialUnaryOp::Logit`], `param < 0.0` disables clamping (`eps = None`, e.g. `-1.0`),
    /// whereas `0.0 <= param <= 0.5` clamps inputs to `[param, 1.0 - param]`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_special_unary(
        &self,
        x: &CudaBuffer,
        out: &mut CudaBuffer,
        x_offset: usize,
        n: usize,
        op: CudaSpecialUnaryOp,
        param: f32,
        dtype: DType,
    ) -> FireResult<PtxCacheHit> {
        const OP: &str = "launch_special_unary";
        self.ensure_pool(x, OP, "x")?;
        self.ensure_pool(out, OP, "out")?;
        if op == CudaSpecialUnaryOp::Logit
            && (param.is_nan() || (param >= 0.0 && (!param.is_finite() || param > 0.5)))
        {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: logit eps param must be < 0.0 (None) or finite in [0.0, 0.5], got {param}"
            )));
        }
        let mut dtype_code = cuda_float_dtype_code(dtype)?;
        let elem_bytes = dtype.byte_size();
        self.ensure_buf_capacity(
            x,
            checked_range_bytes(x_offset, n, elem_bytes, OP, "x")?,
            OP,
            "x",
        )?;
        self.ensure_buf_capacity(
            out,
            checked_elem_bytes(n, elem_bytes, OP, "out")?,
            OP,
            "out",
        )?;
        if n == 0 {
            return Ok(PtxCacheHit::Memory);
        }

        let grid = grid_1d(n, BLOCK_1D, OP)?;
        let mut x_ptr = x.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut x_off = checked_u64(x_offset, OP, "x_offset")?;
        let mut n_u64 = checked_u64(n, OP, "n")?;
        let mut op_code = op.code();
        let mut param_val = param;
        let mut args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut op_code),
            arg_ptr(&mut param_val),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: Buffers belong to `self.pool` with checked capacities and `args` matches
        // `fire_cuda_special_unary(x, out, x_off, n, op_code, param, dtype_code)` ABI exactly.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_special_unary",
                CUDA_SPECIAL_UNARY_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )
        }
    }

    /// Launches `fire_cuda_special_binary` over `n` floating-point elements.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_special_binary(
        &self,
        a: &CudaBuffer,
        b: &CudaBuffer,
        out: &mut CudaBuffer,
        a_offset: usize,
        b_offset: usize,
        n: usize,
        op: CudaSpecialBinaryOp,
        dtype: DType,
    ) -> FireResult<PtxCacheHit> {
        const OP: &str = "launch_special_binary";
        self.ensure_pool(a, OP, "a")?;
        self.ensure_pool(b, OP, "b")?;
        self.ensure_pool(out, OP, "out")?;
        let mut dtype_code = cuda_float_dtype_code(dtype)?;
        let elem_bytes = dtype.byte_size();
        self.ensure_buf_capacity(
            a,
            checked_range_bytes(a_offset, n, elem_bytes, OP, "a")?,
            OP,
            "a",
        )?;
        self.ensure_buf_capacity(
            b,
            checked_range_bytes(b_offset, n, elem_bytes, OP, "b")?,
            OP,
            "b",
        )?;
        self.ensure_buf_capacity(
            out,
            checked_elem_bytes(n, elem_bytes, OP, "out")?,
            OP,
            "out",
        )?;
        if n == 0 {
            return Ok(PtxCacheHit::Memory);
        }

        let grid = grid_1d(n, BLOCK_1D, OP)?;
        let mut a_ptr = a.device_ptr();
        let mut b_ptr = b.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut a_off = checked_u64(a_offset, OP, "a_offset")?;
        let mut b_off = checked_u64(b_offset, OP, "b_offset")?;
        let mut n_u64 = checked_u64(n, OP, "n")?;
        let mut op_code = op.code();
        let mut args = [
            arg_ptr(&mut a_ptr),
            arg_ptr(&mut b_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut a_off),
            arg_ptr(&mut b_off),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut op_code),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: Buffers belong to `self.pool` with checked capacities and `args` matches
        // `fire_cuda_special_binary(a, b, out, a_off, b_off, n, op_code, dtype_code)` ABI exactly.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_special_binary",
                CUDA_SPECIAL_BINARY_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )
        }
    }

    /// Launches `fire_cuda_bitwise_int` over `n` integer/boolean elements (`b` may be `None` for `Not`).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_bitwise_int(
        &self,
        a: &CudaBuffer,
        b: Option<&CudaBuffer>,
        out: &mut CudaBuffer,
        a_offset: usize,
        b_offset: usize,
        n: usize,
        op: CudaBitwiseOp,
        dtype: DType,
    ) -> FireResult<PtxCacheHit> {
        const OP: &str = "launch_bitwise_int";
        self.ensure_pool(a, OP, "a")?;
        if let Some(rhs) = b {
            self.ensure_pool(rhs, OP, "b")?;
        }
        self.ensure_pool(out, OP, "out")?;
        if op != CudaBitwiseOp::Not && b.is_none() {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: binary bitwise op {op:?} requires rhs buffer 'b'"
            )));
        }

        if matches!(dtype, DType::I16 | DType::U16 | DType::U32 | DType::U64) {
            let elem_bytes = dtype.byte_size();
            self.ensure_buf_capacity(
                a,
                checked_range_bytes(a_offset, n, elem_bytes, OP, "a")?,
                OP,
                "a",
            )?;
            if let Some(rhs) = b {
                self.ensure_buf_capacity(
                    rhs,
                    checked_range_bytes(b_offset, n, elem_bytes, OP, "b")?,
                    OP,
                    "b",
                )?;
            }
            self.ensure_buf_capacity(
                out,
                checked_elem_bytes(n, elem_bytes, OP, "out")?,
                OP,
                "out",
            )?;
            if n == 0 {
                return Ok(PtxCacheHit::Memory);
            }
            let grid = grid_1d(n, BLOCK_1D, OP)?;
            let mut a_ptr = a.device_ptr();
            let mut b_ptr = b.map_or(0u64, CudaBuffer::device_ptr);
            let mut out_ptr = out.device_ptr();
            let mut a_off = checked_u64(a_offset, OP, "a_offset")?;
            let mut b_off = checked_u64(b_offset, OP, "b_offset")?;
            let mut n_u64 = checked_u64(n, OP, "n")?;
            let mut op_code = op.code();
            let mut dt17 = cuda_wave13_dtype17_code(dtype);
            let mut args = [
                arg_ptr(&mut a_ptr),
                arg_ptr(&mut b_ptr),
                arg_ptr(&mut out_ptr),
                arg_ptr(&mut a_off),
                arg_ptr(&mut b_off),
                arg_ptr(&mut n_u64),
                arg_ptr(&mut op_code),
                arg_ptr(&mut dt17),
            ];
            // SAFETY: Buffers belong to `self.pool` with checked capacities; `b_ptr` is guarded
            // when `op_code == 3` (`Not`); `args` matches `int17_bitwise_kernel`.
            return unsafe {
                self.launch_cached_kernel(
                    "int17_bitwise_kernel",
                    CUDA_WAVE13_RENORM_LP_SRC,
                    &[],
                    grid,
                    [BLOCK_1D, 1, 1],
                    0,
                    &mut args,
                )
            };
        }

        let mut int_dtype_code = cuda_int_dtype_code(dtype)?;
        let elem_bytes = dtype.byte_size();
        self.ensure_buf_capacity(
            a,
            checked_range_bytes(a_offset, n, elem_bytes, OP, "a")?,
            OP,
            "a",
        )?;
        if let Some(rhs) = b {
            self.ensure_buf_capacity(
                rhs,
                checked_range_bytes(b_offset, n, elem_bytes, OP, "b")?,
                OP,
                "b",
            )?;
        }
        self.ensure_buf_capacity(
            out,
            checked_elem_bytes(n, elem_bytes, OP, "out")?,
            OP,
            "out",
        )?;
        if n == 0 {
            return Ok(PtxCacheHit::Memory);
        }

        let grid = grid_1d(n, BLOCK_1D, OP)?;
        let mut a_ptr = a.device_ptr();
        let mut b_ptr = b.map_or(0u64, CudaBuffer::device_ptr);
        let mut out_ptr = out.device_ptr();
        let mut a_off = checked_u64(a_offset, OP, "a_offset")?;
        let mut b_off = checked_u64(b_offset, OP, "b_offset")?;
        let mut n_u64 = checked_u64(n, OP, "n")?;
        let mut op_code = op.code();
        let mut args = [
            arg_ptr(&mut a_ptr),
            arg_ptr(&mut b_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut a_off),
            arg_ptr(&mut b_off),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut op_code),
            arg_ptr(&mut int_dtype_code),
        ];
        // SAFETY: Buffers belong to `self.pool` with checked capacities; `b_ptr` is never read
        // when `op_code == 3` (`Not`); `args` matches `fire_cuda_bitwise_int` ABI exactly.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_bitwise_int",
                CUDA_BITWISE_INT_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )
        }
    }

    /// Launches `fire_cuda_searchsorted` writing compact `I32` insertion indices.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_searchsorted(
        &self,
        sorted: &CudaBuffer,
        values: &CudaBuffer,
        out_indices: &mut CudaBuffer,
        sorted_offset: usize,
        values_offset: usize,
        num_rows: usize,
        sorted_rows: usize,
        sorted_len: usize,
        values_per_row: usize,
        right: bool,
        dtype: DType,
    ) -> FireResult<PtxCacheHit> {
        const OP: &str = "launch_searchsorted";
        self.ensure_pool(sorted, OP, "sorted")?;
        self.ensure_pool(values, OP, "values")?;
        self.ensure_pool(out_indices, OP, "out_indices")?;
        if sorted_rows != 1 && sorted_rows != num_rows {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: sorted_rows ({sorted_rows}) must be 1 or match num_rows ({num_rows})"
            )));
        }

        let mut dtype_code = cuda_float_dtype_code(dtype)?;
        let elem_bytes = dtype.byte_size();
        let sorted_elems = sorted_rows.checked_mul(sorted_len).ok_or_else(|| {
            FireError::InvalidArgument(format!("{OP}: sorted element count overflow"))
        })?;
        let total_queries = num_rows.checked_mul(values_per_row).ok_or_else(|| {
            FireError::InvalidArgument(format!("{OP}: query element count overflow"))
        })?;

        if sorted_elems > 0 {
            self.ensure_buf_capacity(
                sorted,
                checked_range_bytes(sorted_offset, sorted_elems, elem_bytes, OP, "sorted")?,
                OP,
                "sorted",
            )?;
        }
        self.ensure_buf_capacity(
            values,
            checked_range_bytes(values_offset, total_queries, elem_bytes, OP, "values")?,
            OP,
            "values",
        )?;
        self.ensure_buf_capacity(
            out_indices,
            checked_elem_bytes(total_queries, std::mem::size_of::<i32>(), OP, "out_indices")?,
            OP,
            "out_indices",
        )?;
        if total_queries == 0 {
            return Ok(PtxCacheHit::Memory);
        }

        let grid = grid_1d(total_queries, BLOCK_1D, OP)?;
        let mut sorted_ptr = sorted.device_ptr();
        let mut values_ptr = values.device_ptr();
        let mut out_ptr = out_indices.device_ptr();
        let mut s_off = checked_u64(sorted_offset, OP, "sorted_offset")?;
        let mut v_off = checked_u64(values_offset, OP, "values_offset")?;
        let mut num_rows_u64 = checked_u64(num_rows, OP, "num_rows")?;
        let mut sorted_rows_u64 = checked_u64(sorted_rows, OP, "sorted_rows")?;
        let mut sorted_len_u64 = checked_u64(sorted_len, OP, "sorted_len")?;
        let mut vpr_u64 = checked_u64(values_per_row, OP, "values_per_row")?;
        let mut right_i32: i32 = i32::from(right);
        let mut args = [
            arg_ptr(&mut sorted_ptr),
            arg_ptr(&mut values_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut s_off),
            arg_ptr(&mut v_off),
            arg_ptr(&mut num_rows_u64),
            arg_ptr(&mut sorted_rows_u64),
            arg_ptr(&mut sorted_len_u64),
            arg_ptr(&mut vpr_u64),
            arg_ptr(&mut right_i32),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: Buffers belong to `self.pool` with checked capacities; `sorted_len == 0` never
        // dereferences `sorted_ptr`; `args` matches `fire_cuda_searchsorted` ABI exactly.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_searchsorted",
                CUDA_SEARCHSORTED_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )
        }
    }

    /// Launches `fire_cuda_masked_reduce` along `axis` with boolean/u8 `mask`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_masked_reduce(
        &self,
        x: &CudaBuffer,
        mask: &CudaBuffer,
        out: &mut CudaBuffer,
        x_offset: usize,
        m_offset: usize,
        outer: usize,
        axis: usize,
        inner: usize,
        op: CudaMaskedReduceOp,
        dtype: DType,
    ) -> FireResult<PtxCacheHit> {
        const OP: &str = "launch_masked_reduce";
        self.ensure_pool(x, OP, "x")?;
        self.ensure_pool(mask, OP, "mask")?;
        self.ensure_pool(out, OP, "out")?;
        let mut dtype_code = cuda_float_dtype_code(dtype)?;
        let elem_bytes = dtype.byte_size();

        let total_slices = outer
            .checked_mul(inner)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: outer*inner overflow")))?;
        let in_elems = total_slices.checked_mul(axis).ok_or_else(|| {
            FireError::InvalidArgument(format!("{OP}: input element count overflow"))
        })?;

        if in_elems > 0 {
            self.ensure_buf_capacity(
                x,
                checked_range_bytes(x_offset, in_elems, elem_bytes, OP, "x")?,
                OP,
                "x",
            )?;
            self.ensure_buf_capacity(
                mask,
                checked_range_bytes(m_offset, in_elems, 1, OP, "mask")?,
                OP,
                "mask",
            )?;
        }
        self.ensure_buf_capacity(
            out,
            checked_elem_bytes(total_slices, elem_bytes, OP, "out")?,
            OP,
            "out",
        )?;
        if total_slices == 0 {
            return Ok(PtxCacheHit::Memory);
        }

        let grid = grid_1d(total_slices, BLOCK_1D, OP)?;
        let mut x_ptr = x.device_ptr();
        let mut m_ptr = mask.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut x_off = checked_u64(x_offset, OP, "x_offset")?;
        let mut m_off = checked_u64(m_offset, OP, "m_offset")?;
        let mut outer_u64 = checked_u64(outer, OP, "outer")?;
        let mut axis_u64 = checked_u64(axis, OP, "axis")?;
        let mut inner_u64 = checked_u64(inner, OP, "inner")?;
        let mut op_code = op.code();
        let mut args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut m_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut m_off),
            arg_ptr(&mut outer_u64),
            arg_ptr(&mut axis_u64),
            arg_ptr(&mut inner_u64),
            arg_ptr(&mut op_code),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: Buffers belong to `self.pool` with checked capacities; `axis == 0` never reads
        // `x`/`mask`; `args` matches `fire_cuda_masked_reduce` ABI exactly.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_masked_reduce",
                CUDA_MASKED_REDUCE_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )
        }
    }

    // ------------------------------------------------------------------------
    // Wave 13 17-DType Native CUDA Primitives (`I16`, `U16`, `U32`, `U64` + All 17 DTypes)
    // ------------------------------------------------------------------------

    fn validate_strided_bounds_cuda(
        &self,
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
        self.ensure_buf_capacity(
            buf,
            checked_elem_bytes(req_elems, view.dtype.byte_size(), op, label)?,
            op,
            label,
        )
    }

    /// Native 17x17 dtype cast (`DType::ALL x DType::ALL`) on CUDA supporting contiguous and
    /// arbitrarily strided views with zero CPU fallback.
    pub fn run_cast_dtype(&self, x: TensorView<'_>, dst_dtype: DType) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_cast_dtype";
        if x.dtype == dst_dtype {
            return self.run_contiguous_copy(x);
        }
        let src_buf = match x.buf {
            StorageBuffer::Cuda(b) => b,
            other => {
                return Err(FireError::DeviceMismatch(format!(
                    "{OP}: expected Device::Cuda storage, got {}",
                    other.device()
                )));
            }
        };
        self.ensure_pool(src_buf, OP, "x")?;
        self.validate_strided_bounds_cuda(src_buf, &x, OP, "x")?;
        let numel = x.shape.checked_numel()?;
        let out_bytes = checked_elem_bytes(numel, dst_dtype.byte_size(), OP, "out")?;
        if numel == 0 {
            return self.pool.alloc_zeroed(0);
        }
        let mut out = self.pool.alloc_uninit(out_bytes)?;

        let is_contig = x.is_contiguous();
        let rank = x.shape.rank();
        if rank <= 8 {
            self.launch_cast_strided_p2(
                src_buf,
                &mut out,
                x.offset,
                x.shape.dims(),
                x.strides.as_slice(),
                is_contig,
                x.dtype,
                dst_dtype,
            )?;
            return Ok(out);
        }
        let meta_buf = if is_contig {
            None
        } else {
            let mut meta_bytes = Vec::with_capacity(rank.saturating_mul(16));
            for &d in x.shape.dims() {
                meta_bytes.extend_from_slice(&checked_u64(d, OP, "dim")?.to_le_bytes());
            }
            for &s in x.strides.as_slice() {
                meta_bytes.extend_from_slice(&checked_u64(s, OP, "stride")?.to_le_bytes());
            }
            Some(self.pool.alloc_from_bytes(&meta_bytes)?)
        };

        let mut src_ptr = src_buf.device_ptr();
        let mut dst_ptr = out.device_ptr();
        let mut meta_ptr = meta_buf.as_ref().map_or(0u64, CudaBuffer::device_ptr);
        let mut src_off = checked_u64(x.offset, OP, "x_offset")?;
        let mut n_u64 = checked_u64(numel, OP, "n")?;
        let mut rank_u32 = checked_u32(rank, OP, "rank")?;
        let mut contig_i32 = i32::from(is_contig);
        let mut src_dt = cuda_wave13_dtype17_code(x.dtype);
        let mut dst_dt = cuda_wave13_dtype17_code(dst_dtype);
        let grid = grid_1d(numel, BLOCK_1D, OP)?;

        let mut args = [
            arg_ptr(&mut src_ptr),
            arg_ptr(&mut dst_ptr),
            arg_ptr(&mut meta_ptr),
            arg_ptr(&mut src_off),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut rank_u32),
            arg_ptr(&mut contig_i32),
            arg_ptr(&mut src_dt),
            arg_ptr(&mut dst_dt),
        ];
        // SAFETY: All non-null device buffers belong to `self.pool` with validated capacities;
        // `meta_ptr` is only dereferenced when `is_contig == 0 && rank > 0`; `args` matches
        // `cast_17dtype_kernel` in `CUDA_WAVE13_RENORM_LP_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "cast_17dtype_kernel",
                CUDA_WAVE13_RENORM_LP_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        Ok(out)
    }

    /// Native 17-dtype N-D contiguous copy materializing any strided or offset CUDA view on-device
    /// with zero CPU fallback.
    pub fn run_contiguous_copy(&self, x: TensorView<'_>) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_contiguous_copy";
        let src_buf = match x.buf {
            StorageBuffer::Cuda(b) => b,
            other => {
                return Err(FireError::DeviceMismatch(format!(
                    "{OP}: expected Device::Cuda storage, got {}",
                    other.device()
                )));
            }
        };
        self.ensure_pool(src_buf, OP, "x")?;
        self.validate_strided_bounds_cuda(src_buf, &x, OP, "x")?;
        let numel = x.shape.checked_numel()?;
        let elem_bytes = x.dtype.byte_size();
        let out_bytes = checked_elem_bytes(numel, elem_bytes, OP, "out")?;
        if numel == 0 {
            return self.pool.alloc_zeroed(0);
        }
        let mut out = self.pool.alloc_uninit(out_bytes)?;
        if x.is_dense_zero_offset() && src_buf.len() == out_bytes {
            self.copy_device_to_device(src_buf, &mut out)?;
            return Ok(out);
        }

        let rank = x.shape.rank();
        if rank <= 8 {
            self.launch_strided_to_dense_p2(
                src_buf,
                &mut out,
                x.offset,
                x.shape.dims(),
                x.strides.as_slice(),
                elem_bytes,
            )?;
            return Ok(out);
        }
        let meta_buf = if rank > 0 {
            let mut meta_bytes = Vec::with_capacity(rank.saturating_mul(16));
            for &d in x.shape.dims() {
                meta_bytes.extend_from_slice(&checked_u64(d, OP, "dim")?.to_le_bytes());
            }
            for &s in x.strides.as_slice() {
                meta_bytes.extend_from_slice(&checked_u64(s, OP, "stride")?.to_le_bytes());
            }
            Some(self.pool.alloc_from_bytes(&meta_bytes)?)
        } else {
            None
        };

        let mut src_ptr = src_buf.device_ptr();
        let mut dst_ptr = out.device_ptr();
        let mut meta_ptr = meta_buf.as_ref().map_or(0u64, CudaBuffer::device_ptr);
        let mut src_off = checked_u64(x.offset, OP, "x_offset")?;
        let mut n_u64 = checked_u64(numel, OP, "n")?;
        let mut rank_u32 = checked_u32(rank, OP, "rank")?;
        let mut eb_u32 = checked_u32(elem_bytes, OP, "elem_bytes")?;
        let grid = grid_1d(numel, BLOCK_1D, OP)?;

        let mut args = [
            arg_ptr(&mut src_ptr),
            arg_ptr(&mut dst_ptr),
            arg_ptr(&mut meta_ptr),
            arg_ptr(&mut src_off),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut rank_u32),
            arg_ptr(&mut eb_u32),
        ];
        // SAFETY: All non-null device buffers belong to `self.pool` with validated capacities;
        // `meta_ptr` is only dereferenced when `rank > 0`; `args` matches
        // `contiguous_copy_17dtype_kernel` in `CUDA_WAVE13_RENORM_LP_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "contiguous_copy_17dtype_kernel",
                CUDA_WAVE13_RENORM_LP_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        Ok(out)
    }

    /// Native elementwise comparison (`0=Eq, 1=Ne, 2=Lt, 3=Le, 4=Gt, 5=Ge`) producing `DType::Bool`
    /// across all real scalar dtypes including `I16`, `U16`, `U32`, `U64`.
    pub fn run_int_compare(
        &self,
        a: TensorView<'_>,
        b: TensorView<'_>,
        cmp_code: u32,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_int_compare";
        if cmp_code > 5 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: invalid cmp_code {cmp_code} (expected 0..=5)"
            )));
        }
        if a.dtype != b.dtype || a.dtype.is_complex() {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: requires matching real scalar dtypes, got {} and {}",
                a.dtype, b.dtype
            )));
        }
        if a.shape != b.shape {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: shape mismatch {} vs {}",
                a.shape, b.shape
            )));
        }
        let a_owned = (!a.is_contiguous())
            .then(|| self.run_contiguous_copy(a))
            .transpose()?;
        let b_owned = (!b.is_contiguous())
            .then(|| self.run_contiguous_copy(b))
            .transpose()?;
        let (a_buf, a_off_sz) = match a_owned.as_ref() {
            Some(buf) => (buf, 0usize),
            None => match a.buf {
                StorageBuffer::Cuda(buf) => {
                    self.ensure_pool(buf, OP, "a")?;
                    self.validate_strided_bounds_cuda(buf, &a, OP, "a")?;
                    (buf, a.offset)
                }
                other => {
                    return Err(FireError::DeviceMismatch(format!(
                        "{OP}: expected Device::Cuda for 'a', got {}",
                        other.device()
                    )));
                }
            },
        };
        let (b_buf, b_off_sz) = match b_owned.as_ref() {
            Some(buf) => (buf, 0usize),
            None => match b.buf {
                StorageBuffer::Cuda(buf) => {
                    self.ensure_pool(buf, OP, "b")?;
                    self.validate_strided_bounds_cuda(buf, &b, OP, "b")?;
                    (buf, b.offset)
                }
                other => {
                    return Err(FireError::DeviceMismatch(format!(
                        "{OP}: expected Device::Cuda for 'b', got {}",
                        other.device()
                    )));
                }
            },
        };
        let n = a.shape.checked_numel()?;
        let out = self.pool.alloc_zeroed(n)?;
        if n == 0 {
            return Ok(out);
        }

        let mut a_ptr = a_buf.device_ptr();
        let mut b_ptr = b_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut a_off = checked_u64(a_off_sz, OP, "a_offset")?;
        let mut b_off = checked_u64(b_off_sz, OP, "b_offset")?;
        let mut n_u64 = checked_u64(n, OP, "n")?;
        let mut cmp = cmp_code;
        let mut dt17 = cuda_wave13_dtype17_code(a.dtype);
        let grid = grid_1d(n, BLOCK_1D, OP)?;

        let mut args = [
            arg_ptr(&mut a_ptr),
            arg_ptr(&mut b_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut a_off),
            arg_ptr(&mut b_off),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut cmp),
            arg_ptr(&mut dt17),
        ];
        // SAFETY: All device buffers belong to `self.pool` with validated bounds; `args` matches
        // `int17_compare_kernel` in `CUDA_WAVE13_RENORM_LP_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "int17_compare_kernel",
                CUDA_WAVE13_RENORM_LP_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        Ok(out)
    }

    /// Native integer axis reduction (`0=Sum, 1=Prod, 2=Max, 3=Min`) across all signed/unsigned
    /// integer dtypes (`I8`, `U8`, `I16`, `U16`, `I32`, `U32`, `I64`, `U64`) with configurable
    /// integer output dtype.
    pub fn run_int_reduce17(
        &self,
        x: TensorView<'_>,
        dim: usize,
        op_code: u32,
        out_dtype: DType,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_int_reduce17";
        if op_code > 3 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: invalid op_code {op_code} (expected 0=Sum, 1=Prod, 2=Max, 3=Min)"
            )));
        }
        if !x.dtype.is_integer() || !out_dtype.is_integer() {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: requires integer input and output dtypes, got {} -> {out_dtype}",
                x.dtype
            )));
        }
        let rank = x.shape.rank();
        let (outer, axis, inner) = if rank == 0 {
            if dim != 0 {
                return Err(FireError::InvalidArgument(format!(
                    "{OP}: dim {dim} out of range for 0-D scalar"
                )));
            }
            (1usize, 1usize, 1usize)
        } else {
            if dim >= rank {
                return Err(FireError::InvalidArgument(format!(
                    "{OP}: dim {dim} out of range for shape {}",
                    x.shape
                )));
            }
            let dims = x.shape.dims();
            let o = dims[..dim].iter().try_fold(1usize, |acc, &d| {
                acc.checked_mul(d)
                    .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: outer overflow")))
            })?;
            let inn = dims[dim + 1..].iter().try_fold(1usize, |acc, &d| {
                acc.checked_mul(d)
                    .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: inner overflow")))
            })?;
            (o, dims[dim], inn)
        };
        if axis == 0 && (op_code == 2 || op_code == 3) {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: cannot compute integer max/min over empty dimension {dim}"
            )));
        }
        let x_owned = (!x.is_contiguous())
            .then(|| self.run_contiguous_copy(x))
            .transpose()?;
        let (x_buf, x_off_sz) = match x_owned.as_ref() {
            Some(buf) => (buf, 0usize),
            None => match x.buf {
                StorageBuffer::Cuda(buf) => {
                    self.ensure_pool(buf, OP, "x")?;
                    self.validate_strided_bounds_cuda(buf, &x, OP, "x")?;
                    (buf, x.offset)
                }
                other => {
                    return Err(FireError::DeviceMismatch(format!(
                        "{OP}: expected Device::Cuda for 'x', got {}",
                        other.device()
                    )));
                }
            },
        };
        let slices = outer
            .checked_mul(inner)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: slices overflow")))?;
        let out_bytes = checked_elem_bytes(slices, out_dtype.byte_size(), OP, "out")?;
        let out = self.pool.alloc_zeroed(out_bytes)?;
        if slices == 0 {
            return Ok(out);
        }

        let mut x_ptr = x_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut x_off = checked_u64(x_off_sz, OP, "x_offset")?;
        let mut outer_u64 = checked_u64(outer, OP, "outer")?;
        let mut axis_u64 = checked_u64(axis, OP, "axis")?;
        let mut inner_u64 = checked_u64(inner, OP, "inner")?;
        let mut op_u32 = op_code;
        let mut in_dt = cuda_wave13_dtype17_code(x.dtype);
        let mut out_dt = cuda_wave13_dtype17_code(out_dtype);
        let grid = grid_1d(slices, BLOCK_1D, OP)?;

        let mut args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut outer_u64),
            arg_ptr(&mut axis_u64),
            arg_ptr(&mut inner_u64),
            arg_ptr(&mut op_u32),
            arg_ptr(&mut in_dt),
            arg_ptr(&mut out_dt),
        ];
        // SAFETY: All device buffers belong to `self.pool` with validated bounds; `args` matches
        // `int17_reduce_kernel` in `CUDA_WAVE13_RENORM_LP_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "int17_reduce_kernel",
                CUDA_WAVE13_RENORM_LP_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        Ok(out)
    }

    /// Native 17-dtype `where(cond, a, b)` selection on CUDA with zero CPU fallback.
    pub fn run_where17(
        &self,
        cond: TensorView<'_>,
        a: TensorView<'_>,
        b: TensorView<'_>,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_where17";
        if cond.dtype != DType::Bool {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: cond must have dtype Bool, got {}",
                cond.dtype
            )));
        }
        if a.dtype != b.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: a ({}) and b ({}) dtype mismatch",
                a.dtype, b.dtype
            )));
        }
        if cond.shape != a.shape || a.shape != b.shape {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: shape mismatch cond={}, a={}, b={}",
                cond.shape, a.shape, b.shape
            )));
        }
        let c_owned = (!cond.is_contiguous())
            .then(|| self.run_contiguous_copy(cond))
            .transpose()?;
        let a_owned = (!a.is_contiguous())
            .then(|| self.run_contiguous_copy(a))
            .transpose()?;
        let b_owned = (!b.is_contiguous())
            .then(|| self.run_contiguous_copy(b))
            .transpose()?;
        let (c_buf, c_off_sz) = match c_owned.as_ref() {
            Some(buf) => (buf, 0usize),
            None => match cond.buf {
                StorageBuffer::Cuda(buf) => {
                    self.ensure_pool(buf, OP, "cond")?;
                    self.validate_strided_bounds_cuda(buf, &cond, OP, "cond")?;
                    (buf, cond.offset)
                }
                other => {
                    return Err(FireError::DeviceMismatch(format!(
                        "{OP}: expected Device::Cuda for 'cond', got {}",
                        other.device()
                    )));
                }
            },
        };
        let (a_buf, a_off_sz) = match a_owned.as_ref() {
            Some(buf) => (buf, 0usize),
            None => match a.buf {
                StorageBuffer::Cuda(buf) => {
                    self.ensure_pool(buf, OP, "a")?;
                    self.validate_strided_bounds_cuda(buf, &a, OP, "a")?;
                    (buf, a.offset)
                }
                other => {
                    return Err(FireError::DeviceMismatch(format!(
                        "{OP}: expected Device::Cuda for 'a', got {}",
                        other.device()
                    )));
                }
            },
        };
        let (b_buf, b_off_sz) = match b_owned.as_ref() {
            Some(buf) => (buf, 0usize),
            None => match b.buf {
                StorageBuffer::Cuda(buf) => {
                    self.ensure_pool(buf, OP, "b")?;
                    self.validate_strided_bounds_cuda(buf, &b, OP, "b")?;
                    (buf, b.offset)
                }
                other => {
                    return Err(FireError::DeviceMismatch(format!(
                        "{OP}: expected Device::Cuda for 'b', got {}",
                        other.device()
                    )));
                }
            },
        };
        let n = a.shape.checked_numel()?;
        let elem_bytes = a.dtype.byte_size();
        let out_bytes = checked_elem_bytes(n, elem_bytes, OP, "out")?;
        let out = self.pool.alloc_zeroed(out_bytes)?;
        if n == 0 {
            return Ok(out);
        }

        let mut c_ptr = c_buf.device_ptr();
        let mut a_ptr = a_buf.device_ptr();
        let mut b_ptr = b_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut c_off = checked_u64(c_off_sz, OP, "c_offset")?;
        let mut a_off = checked_u64(a_off_sz, OP, "a_offset")?;
        let mut b_off = checked_u64(b_off_sz, OP, "b_offset")?;
        let mut n_u64 = checked_u64(n, OP, "n")?;
        let mut eb_u32 = checked_u32(elem_bytes, OP, "elem_bytes")?;
        let grid = grid_1d(n, BLOCK_1D, OP)?;

        let mut args = [
            arg_ptr(&mut c_ptr),
            arg_ptr(&mut a_ptr),
            arg_ptr(&mut b_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut c_off),
            arg_ptr(&mut a_off),
            arg_ptr(&mut b_off),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut eb_u32),
        ];
        // SAFETY: All device buffers belong to `self.pool` with validated bounds; `args` matches
        // `int17_where_kernel` in `CUDA_WAVE13_RENORM_LP_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "int17_where_kernel",
                CUDA_WAVE13_RENORM_LP_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        Ok(out)
    }

    /// Native 17-dtype bounds-checked `gather(x, dim, index)` on CUDA supporting `I32`/`I64` indices.
    pub fn run_gather17(
        &self,
        x: TensorView<'_>,
        dim: usize,
        index: TensorView<'_>,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_gather17";
        let mut idx_is_i64: i32 = match index.dtype {
            DType::I32 => 0,
            DType::I64 => 1,
            other => {
                return Err(FireError::DTypeMismatch(format!(
                    "{OP}: index must be I32 or I64, got {other}"
                )));
            }
        };
        let rank = x.shape.rank();
        if rank == 0 || dim >= rank || index.shape.rank() != rank {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: incompatible x={}, index={}, dim={dim}",
                x.shape, index.shape
            )));
        }
        let xd = x.shape.dims();
        let id = index.shape.dims();
        for d in 0..rank {
            if d != dim && id[d] != xd[d] {
                return Err(FireError::ShapeMismatch(format!(
                    "{OP}: index shape {} must match x shape {} along dim {d}",
                    index.shape, x.shape
                )));
            }
        }
        let outer = xd[..dim].iter().try_fold(1usize, |acc, &d| {
            acc.checked_mul(d)
                .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: outer overflow")))
        })?;
        let inner = xd[dim + 1..].iter().try_fold(1usize, |acc, &d| {
            acc.checked_mul(d)
                .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: inner overflow")))
        })?;
        let src_dim = xd[dim];
        let idx_dim = id[dim];

        let x_owned = (!x.is_contiguous())
            .then(|| self.run_contiguous_copy(x))
            .transpose()?;
        let i_owned = (!index.is_contiguous())
            .then(|| self.run_contiguous_copy(index))
            .transpose()?;
        let (x_buf, x_off_sz) = match x_owned.as_ref() {
            Some(buf) => (buf, 0usize),
            None => match x.buf {
                StorageBuffer::Cuda(buf) => {
                    self.ensure_pool(buf, OP, "x")?;
                    self.validate_strided_bounds_cuda(buf, &x, OP, "x")?;
                    (buf, x.offset)
                }
                other => {
                    return Err(FireError::DeviceMismatch(format!(
                        "{OP}: expected Device::Cuda for 'x', got {}",
                        other.device()
                    )));
                }
            },
        };
        let (i_buf, i_off_sz) = match i_owned.as_ref() {
            Some(buf) => (buf, 0usize),
            None => match index.buf {
                StorageBuffer::Cuda(buf) => {
                    self.ensure_pool(buf, OP, "index")?;
                    self.validate_strided_bounds_cuda(buf, &index, OP, "index")?;
                    (buf, index.offset)
                }
                other => {
                    return Err(FireError::DeviceMismatch(format!(
                        "{OP}: expected Device::Cuda for 'index', got {}",
                        other.device()
                    )));
                }
            },
        };

        let total = index.shape.checked_numel()?;
        let elem_bytes = x.dtype.byte_size();
        let out_bytes = checked_elem_bytes(total, elem_bytes, OP, "out")?;
        let out = self.pool.alloc_zeroed(out_bytes)?;
        if total == 0 {
            return Ok(out);
        }
        let err_flag = self.pool.alloc_zeroed(4)?;

        let mut x_ptr = x_buf.device_ptr();
        let mut idx_ptr = i_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut err_ptr = err_flag.device_ptr();
        let mut x_off = checked_u64(x_off_sz, OP, "x_off")?;
        let mut idx_off = checked_u64(i_off_sz, OP, "idx_off")?;
        let mut outer_u64 = checked_u64(outer, OP, "outer")?;
        let mut src_dim_u64 = checked_u64(src_dim, OP, "src_dim")?;
        let mut idx_dim_u64 = checked_u64(idx_dim, OP, "idx_dim")?;
        let mut inner_u64 = checked_u64(inner, OP, "inner")?;
        let mut eb_u32 = checked_u32(elem_bytes, OP, "elem_bytes")?;
        let grid = grid_1d(total, BLOCK_1D, OP)?;

        let mut args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut idx_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut err_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut idx_off),
            arg_ptr(&mut outer_u64),
            arg_ptr(&mut src_dim_u64),
            arg_ptr(&mut idx_dim_u64),
            arg_ptr(&mut inner_u64),
            arg_ptr(&mut idx_is_i64),
            arg_ptr(&mut eb_u32),
        ];
        // SAFETY: All device buffers belong to `self.pool` with validated bounds; `args` matches
        // `int17_gather_kernel` in `CUDA_WAVE13_RENORM_LP_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "int17_gather_kernel",
                CUDA_WAVE13_RENORM_LP_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        let raw_flag = err_flag.read_to_host_bytes()?;
        if raw_flag.len() >= 4
            && u32::from_le_bytes([raw_flag[0], raw_flag[1], raw_flag[2], raw_flag[3]]) != 0
        {
            return Err(FireError::OutOfBounds(format!(
                "{OP}: gather index out of bounds for dim {dim} size {src_dim}"
            )));
        }
        Ok(out)
    }

    /// Native 17-dtype bounds-checked `index_select(x, dim, index)` on CUDA supporting `I32`/`I64`
    /// 1D index tensors across all 17 dtypes (including `I16`, `U16`, `U32`, `U64`).
    pub fn run_index_select17(
        &self,
        x: TensorView<'_>,
        dim: usize,
        index: TensorView<'_>,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_index_select17";
        let mut idx_is_i64: i32 = match index.dtype {
            DType::I32 => 0,
            DType::I64 => 1,
            other => {
                return Err(FireError::DTypeMismatch(format!(
                    "{OP}: index must be I32 or I64, got {other}"
                )));
            }
        };
        if index.shape.rank() != 1 {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: index must be 1D, got {}",
                index.shape
            )));
        }
        let rank = x.shape.rank();
        if rank == 0 || dim >= rank {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: dim {dim} out of range for shape {}",
                x.shape
            )));
        }
        let xd = x.shape.dims();
        let outer = xd[..dim].iter().try_fold(1usize, |acc, &d| {
            acc.checked_mul(d)
                .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: outer overflow")))
        })?;
        let inner = xd[dim + 1..].iter().try_fold(1usize, |acc, &d| {
            acc.checked_mul(d)
                .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: inner overflow")))
        })?;
        let src_dim = xd[dim];
        let idx_len = index.shape.dims()[0];

        let x_owned = (!x.is_contiguous())
            .then(|| self.run_contiguous_copy(x))
            .transpose()?;
        let i_owned = (!index.is_contiguous())
            .then(|| self.run_contiguous_copy(index))
            .transpose()?;
        let (x_buf, x_off_sz) = match x_owned.as_ref() {
            Some(buf) => (buf, 0usize),
            None => match x.buf {
                StorageBuffer::Cuda(buf) => {
                    self.ensure_pool(buf, OP, "x")?;
                    self.validate_strided_bounds_cuda(buf, &x, OP, "x")?;
                    (buf, x.offset)
                }
                other => {
                    return Err(FireError::DeviceMismatch(format!(
                        "{OP}: expected Device::Cuda for 'x', got {}",
                        other.device()
                    )));
                }
            },
        };
        let (i_buf, i_off_sz) = match i_owned.as_ref() {
            Some(buf) => (buf, 0usize),
            None => match index.buf {
                StorageBuffer::Cuda(buf) => {
                    self.ensure_pool(buf, OP, "index")?;
                    self.validate_strided_bounds_cuda(buf, &index, OP, "index")?;
                    (buf, index.offset)
                }
                other => {
                    return Err(FireError::DeviceMismatch(format!(
                        "{OP}: expected Device::Cuda for 'index', got {}",
                        other.device()
                    )));
                }
            },
        };

        let total = outer
            .checked_mul(idx_len)
            .and_then(|v| v.checked_mul(inner))
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: output numel overflow")))?;
        let elem_bytes = x.dtype.byte_size();
        let out_bytes = checked_elem_bytes(total, elem_bytes, OP, "out")?;
        let out = self.pool.alloc_zeroed(out_bytes)?;
        if total == 0 {
            return Ok(out);
        }
        let err_flag = self.pool.alloc_zeroed(4)?;

        let mut x_ptr = x_buf.device_ptr();
        let mut idx_ptr = i_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut err_ptr = err_flag.device_ptr();
        let mut x_off = checked_u64(x_off_sz, OP, "x_off")?;
        let mut idx_off = checked_u64(i_off_sz, OP, "idx_off")?;
        let mut outer_u64 = checked_u64(outer, OP, "outer")?;
        let mut src_dim_u64 = checked_u64(src_dim, OP, "src_dim")?;
        let mut idx_len_u64 = checked_u64(idx_len, OP, "idx_len")?;
        let mut inner_u64 = checked_u64(inner, OP, "inner")?;
        let mut eb_u32 = checked_u32(elem_bytes, OP, "elem_bytes")?;
        let grid = grid_1d(total, BLOCK_1D, OP)?;

        let mut args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut idx_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut err_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut idx_off),
            arg_ptr(&mut outer_u64),
            arg_ptr(&mut src_dim_u64),
            arg_ptr(&mut idx_len_u64),
            arg_ptr(&mut inner_u64),
            arg_ptr(&mut idx_is_i64),
            arg_ptr(&mut eb_u32),
        ];
        // SAFETY: All device buffers belong to `self.pool` with validated bounds; `args` matches
        // `int17_index_select_kernel` in `CUDA_WAVE13_RENORM_LP_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "int17_index_select_kernel",
                CUDA_WAVE13_RENORM_LP_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        let raw_flag = err_flag.read_to_host_bytes()?;
        if raw_flag.len() >= 4
            && u32::from_le_bytes([raw_flag[0], raw_flag[1], raw_flag[2], raw_flag[3]]) != 0
        {
            return Err(FireError::OutOfBounds(format!(
                "{OP}: index_select index out of bounds for dim {dim} size {src_dim}"
            )));
        }
        Ok(out)
    }
}

// ============================================================================
// Shared Mock Kernel Math & Host-RAM CUDA Simulator (Non-Hardware Testing)
// ============================================================================

pub(crate) mod mock_math {
    use fire_types::DType;

    use crate::cpu::elementwise::{apply_binary_f32, apply_unary_f32, erf_f64, erfc_f64};
    use crate::cpu::quant_adv::NF4_CODEBOOK;
    use crate::cpu::special_ops::{
        bessel_j0_f64, bessel_j1_f64, digamma_f64, i0_f64, i1_f64, lgamma_f64, ndtr_f64,
    };
    use crate::{BinaryOp, UnaryOp};

    #[inline]
    pub(crate) fn elem_bytes_for_float_code(dtype_code: i32) -> usize {
        match dtype_code {
            0 => 4,
            1 | 2 => 2,
            3 | 4 => 1,
            _ => 4,
        }
    }

    #[inline]
    pub(crate) fn load_float_elem(buf: &[u8], idx: usize, dtype_code: i32) -> f32 {
        match dtype_code {
            0 => {
                let s = idx.saturating_mul(4);
                buf.get(s..s + 4)
                    .map_or(0.0, |b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            }
            1 => {
                let s = idx.saturating_mul(2);
                buf.get(s..s + 2).map_or(0.0, |b| {
                    DType::f16_bits_to_f32(u16::from_le_bytes([b[0], b[1]]))
                })
            }
            2 => {
                let s = idx.saturating_mul(2);
                buf.get(s..s + 2).map_or(0.0, |b| {
                    DType::bf16_bits_to_f32(u16::from_le_bytes([b[0], b[1]]))
                })
            }
            3 => buf
                .get(idx)
                .map_or(0.0, |&b| DType::f8e4m3fn_bits_to_f32(b)),
            4 => buf.get(idx).map_or(0.0, |&b| DType::f8e5m2_bits_to_f32(b)),
            _ => 0.0,
        }
    }

    #[inline]
    pub(crate) fn store_float_elem(buf: &mut [u8], idx: usize, dtype_code: i32, val: f32) {
        match dtype_code {
            0 => {
                let s = idx.saturating_mul(4);
                if let Some(dst) = buf.get_mut(s..s + 4) {
                    dst.copy_from_slice(&val.to_le_bytes());
                }
            }
            1 => {
                let s = idx.saturating_mul(2);
                if let Some(dst) = buf.get_mut(s..s + 2) {
                    dst.copy_from_slice(&DType::f32_to_f16_bits(val).to_le_bytes());
                }
            }
            2 => {
                let s = idx.saturating_mul(2);
                if let Some(dst) = buf.get_mut(s..s + 2) {
                    dst.copy_from_slice(&DType::f32_to_bf16_bits(val).to_le_bytes());
                }
            }
            3 => {
                if let Some(dst) = buf.get_mut(idx) {
                    *dst = DType::f32_to_f8e4m3fn_bits(val);
                }
            }
            4 => {
                if let Some(dst) = buf.get_mut(idx) {
                    *dst = DType::f32_to_f8e5m2_bits(val);
                }
            }
            _ => {}
        }
    }

    #[inline]
    pub(crate) fn read_f32_le(buf: &[u8], idx: usize) -> f32 {
        let s = idx.saturating_mul(4);
        buf.get(s..s + 4)
            .map_or(0.0, |b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    #[inline]
    pub(crate) fn write_f32_le(buf: &mut [u8], idx: usize, val: f32) {
        let s = idx.saturating_mul(4);
        if let Some(dst) = buf.get_mut(s..s + 4) {
            dst.copy_from_slice(&val.to_le_bytes());
        }
    }

    #[inline]
    pub(crate) fn write_i32_le(buf: &mut [u8], idx: usize, val: i32) {
        let s = idx.saturating_mul(4);
        if let Some(dst) = buf.get_mut(s..s + 4) {
            dst.copy_from_slice(&val.to_le_bytes());
        }
    }

    #[inline]
    pub(crate) fn unary_from_code(code: u32) -> Option<UnaryOp> {
        match code {
            0 => Some(UnaryOp::Neg),
            1 => Some(UnaryOp::Abs),
            2 => Some(UnaryOp::Exp),
            3 => Some(UnaryOp::Log),
            4 => Some(UnaryOp::Sqrt),
            5 => Some(UnaryOp::Rsqrt),
            6 => Some(UnaryOp::Silu),
            7 => Some(UnaryOp::Gelu),
            8 => Some(UnaryOp::Relu),
            9 => Some(UnaryOp::Tanh),
            10 => Some(UnaryOp::Sigmoid),
            11 => Some(UnaryOp::Sin),
            12 => Some(UnaryOp::Cos),
            13 => Some(UnaryOp::Square),
            14 => Some(UnaryOp::Reciprocal),
            15 => Some(UnaryOp::Asin),
            16 => Some(UnaryOp::Acos),
            17 => Some(UnaryOp::Atan),
            18 => Some(UnaryOp::Sinh),
            19 => Some(UnaryOp::Cosh),
            20 => Some(UnaryOp::Erf),
            21 => Some(UnaryOp::Erfc),
            22 => Some(UnaryOp::Expm1),
            23 => Some(UnaryOp::Log1p),
            24 => Some(UnaryOp::Floor),
            25 => Some(UnaryOp::Ceil),
            26 => Some(UnaryOp::Round),
            27 => Some(UnaryOp::Trunc),
            28 => Some(UnaryOp::Sign),
            29 => Some(UnaryOp::Acosh),
            30 => Some(UnaryOp::Asinh),
            31 => Some(UnaryOp::Atanh),
            _ => None,
        }
    }

    #[inline]
    pub(crate) fn binary_from_code(code: u32) -> Option<BinaryOp> {
        match code {
            0 => Some(BinaryOp::Add),
            1 => Some(BinaryOp::Sub),
            2 => Some(BinaryOp::Mul),
            3 => Some(BinaryOp::Div),
            4 => Some(BinaryOp::Maximum),
            5 => Some(BinaryOp::Minimum),
            _ => None,
        }
    }

    pub(crate) fn eval_unary(
        x: &[u8],
        out: &mut [u8],
        x_off: usize,
        n: usize,
        op_code: u32,
        dtype_code: i32,
    ) {
        let Some(op) = unary_from_code(op_code) else {
            return;
        };
        for i in 0..n {
            let v = load_float_elem(x, x_off + i, dtype_code);
            store_float_elem(out, i, dtype_code, apply_unary_f32(op, v));
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn eval_binary_dense(
        a: &[u8],
        b: &[u8],
        out: &mut [u8],
        a_off: usize,
        b_off: usize,
        n: usize,
        op_code: u32,
        dtype_code: i32,
    ) {
        let Some(op) = binary_from_code(op_code) else {
            return;
        };
        for i in 0..n {
            let av = load_float_elem(a, a_off + i, dtype_code);
            let bv = load_float_elem(b, b_off + i, dtype_code);
            store_float_elem(out, i, dtype_code, apply_binary_f32(op, av, bv));
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn eval_matmul_tiled(
        a: &[u8],
        b: &[u8],
        c: &mut [u8],
        a_off: usize,
        b_off: usize,
        batch: usize,
        m: usize,
        k: usize,
        n: usize,
        dtype_code: i32,
    ) {
        for bi in 0..batch {
            let ab = a_off + bi * m * k;
            let bb = b_off + bi * k * n;
            let cb = bi * m * n;
            for r in 0..m {
                for col in 0..n {
                    let mut acc = 0.0f32;
                    for p in 0..k {
                        acc += load_float_elem(a, ab + r * k + p, dtype_code)
                            * load_float_elem(b, bb + p * n + col, dtype_code);
                    }
                    store_float_elem(c, cb + r * n + col, dtype_code, acc);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn eval_sgemm_row_major(
        a_row: &[u8],
        b_row: &[u8],
        c_row: &mut [u8],
        m: usize,
        n: usize,
        k: usize,
        lda: usize,
        ldb: usize,
        ldc: usize,
        alpha: f32,
        beta: f32,
    ) {
        for r in 0..m {
            for col in 0..n {
                let mut acc = 0.0f32;
                for p in 0..k {
                    acc += read_f32_le(a_row, r * ldb + p) * read_f32_le(b_row, p * lda + col);
                }
                let out_val = if beta == 0.0 {
                    alpha * acc
                } else {
                    alpha * acc + beta * read_f32_le(c_row, r * ldc + col)
                };
                write_f32_le(c_row, r * ldc + col, out_val);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn eval_softmax(
        x: &[u8],
        out: &mut [u8],
        x_off: usize,
        outer: usize,
        axis: usize,
        inner: usize,
        log_mode: bool,
        dtype_code: i32,
    ) {
        if axis == 0 {
            return;
        }
        for o in 0..outer {
            for i in 0..inner {
                let base = o * axis * inner + i;
                let mut max_v = load_float_elem(x, x_off + base, dtype_code);
                for a in 1..axis {
                    let v = load_float_elem(x, x_off + base + a * inner, dtype_code);
                    if v.is_nan() || (!max_v.is_nan() && v > max_v) {
                        max_v = v;
                    }
                }
                let mut sum_exp = 0.0f32;
                for a in 0..axis {
                    let v = load_float_elem(x, x_off + base + a * inner, dtype_code);
                    sum_exp += (v - max_v).exp();
                }
                if log_mode {
                    let lse = sum_exp.ln();
                    for a in 0..axis {
                        let v = load_float_elem(x, x_off + base + a * inner, dtype_code);
                        store_float_elem(out, base + a * inner, dtype_code, (v - max_v) - lse);
                    }
                } else {
                    let inv = 1.0f32 / sum_exp;
                    for a in 0..axis {
                        let v = load_float_elem(x, x_off + base + a * inner, dtype_code);
                        store_float_elem(
                            out,
                            base + a * inner,
                            dtype_code,
                            (v - max_v).exp() * inv,
                        );
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn eval_rms_norm(
        x: &[u8],
        w: Option<&[u8]>,
        out: &mut [u8],
        x_off: usize,
        w_off: usize,
        rows: usize,
        dim: usize,
        eps: f32,
        dtype_code: i32,
    ) {
        if dim == 0 {
            return;
        }
        for r in 0..rows {
            let base = r * dim;
            let mut sum_sq = 0.0f32;
            for d in 0..dim {
                let v = load_float_elem(x, x_off + base + d, dtype_code);
                sum_sq += v * v;
            }
            let inv_rms = 1.0f32 / (sum_sq / (dim as f32) + eps).sqrt();
            for d in 0..dim {
                let v = load_float_elem(x, x_off + base + d, dtype_code);
                let wv = w.map_or(1.0f32, |wb| load_float_elem(wb, w_off + d, dtype_code));
                store_float_elem(out, base + d, dtype_code, v * inv_rms * wv);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn eval_layer_norm(
        x: &[u8],
        w: Option<&[u8]>,
        b: Option<&[u8]>,
        out: &mut [u8],
        mut mean_out: Option<&mut [u8]>,
        mut rstd_out: Option<&mut [u8]>,
        x_off: usize,
        w_off: usize,
        b_off: usize,
        rows: usize,
        dim: usize,
        eps: f32,
        dtype_code: i32,
    ) {
        if dim == 0 {
            return;
        }
        for r in 0..rows {
            let base = r * dim;
            let mut mean = 0.0f32;
            let mut m2 = 0.0f32;
            for d in 0..dim {
                let v = load_float_elem(x, x_off + base + d, dtype_code);
                let delta = v - mean;
                mean += delta / ((d + 1) as f32);
                m2 += delta * (v - mean);
            }
            let rstd = 1.0f32 / (m2 / (dim as f32) + eps).sqrt();
            if let Some(ref mut mb) = mean_out {
                write_f32_le(mb, r, mean);
            }
            if let Some(ref mut rb) = rstd_out {
                write_f32_le(rb, r, rstd);
            }
            for d in 0..dim {
                let v = load_float_elem(x, x_off + base + d, dtype_code);
                let mut y = (v - mean) * rstd;
                if let Some(wb) = w {
                    y *= load_float_elem(wb, w_off + d, dtype_code);
                }
                if let Some(bb) = b {
                    y += load_float_elem(bb, b_off + d, dtype_code);
                }
                store_float_elem(out, base + d, dtype_code, y);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn eval_reduce_axis(
        x: &[u8],
        out: &mut [u8],
        x_off: usize,
        outer: usize,
        axis: usize,
        inner: usize,
        op_code: u32,
        dtype_code: i32,
    ) {
        for o in 0..outer {
            for i in 0..inner {
                let slice = o * inner + i;
                if axis == 0 {
                    let empty = match op_code {
                        1 | 2 => f32::NAN,
                        3 => f32::NEG_INFINITY,
                        4 => f32::INFINITY,
                        _ => 0.0,
                    };
                    store_float_elem(out, slice, dtype_code, empty);
                    continue;
                }
                let base = o * axis * inner + i;
                let res = match op_code {
                    0 | 1 | 5 => {
                        let mut acc = 0.0f32;
                        for a in 0..axis {
                            let v = load_float_elem(x, x_off + base + a * inner, dtype_code);
                            acc += if op_code == 5 { v * v } else { v };
                        }
                        if op_code == 1 {
                            acc / (axis as f32)
                        } else {
                            acc
                        }
                    }
                    2 => {
                        let mut mean = 0.0f32;
                        let mut m2 = 0.0f32;
                        for a in 0..axis {
                            let v = load_float_elem(x, x_off + base + a * inner, dtype_code);
                            let delta = v - mean;
                            mean += delta / ((a + 1) as f32);
                            m2 += delta * (v - mean);
                        }
                        m2 / (axis as f32)
                    }
                    3 => {
                        let mut best = load_float_elem(x, x_off + base, dtype_code);
                        for a in 1..axis {
                            let v = load_float_elem(x, x_off + base + a * inner, dtype_code);
                            if v.is_nan() || (!best.is_nan() && v > best) {
                                best = v;
                            }
                        }
                        best
                    }
                    _ => {
                        let mut best = load_float_elem(x, x_off + base, dtype_code);
                        for a in 1..axis {
                            let v = load_float_elem(x, x_off + base + a * inner, dtype_code);
                            if v.is_nan() || (!best.is_nan() && v < best) {
                                best = v;
                            }
                        }
                        best
                    }
                };
                store_float_elem(out, slice, dtype_code, res);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn eval_int4_linear(
        x: &[u8],
        w_packed: &[u8],
        scales: &[u8],
        zeros_u8: Option<&[u8]>,
        zeros_f32: Option<&[u8]>,
        bias: Option<&[u8]>,
        out: &mut [u8],
        x_off: usize,
        w_off: usize,
        s_off: usize,
        z_off: usize,
        b_off: usize,
        m: usize,
        out_features: usize,
        in_features: usize,
        packed_cols: usize,
        group_size: usize,
        num_groups: usize,
        dtype_code: i32,
    ) {
        if group_size == 0 {
            return;
        }
        for row in 0..m {
            let x_base = x_off + row * in_features;
            for o in 0..out_features {
                let w_row = w_off + o * packed_cols;
                let g_row = o * num_groups;
                let mut acc = 0.0f32;
                for k in 0..in_features {
                    let byte = w_packed.get(w_row + (k >> 1)).copied().unwrap_or(0);
                    let nibble = if (k & 1) == 0 {
                        byte & 0x0F
                    } else {
                        (byte >> 4) & 0x0F
                    };
                    let g_idx = g_row + (k / group_size);
                    let sc = read_f32_le(scales, s_off + g_idx);
                    let zp = if let Some(zb) = zeros_u8 {
                        f32::from(zb.get(z_off + g_idx).copied().unwrap_or(8))
                    } else if let Some(zf) = zeros_f32 {
                        read_f32_le(zf, z_off + g_idx)
                    } else {
                        8.0f32
                    };
                    let w_hat = (f32::from(nibble) - zp) * sc;
                    acc += load_float_elem(x, x_base + k, dtype_code) * w_hat;
                }
                if let Some(bb) = bias {
                    acc += load_float_elem(bb, b_off + o, dtype_code);
                }
                store_float_elem(out, row * out_features + o, dtype_code, acc);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn eval_nf4_linear(
        x: &[u8],
        w_packed: &[u8],
        absmax: &[u8],
        dq_scales: Option<&[u8]>,
        bias: Option<&[u8]>,
        out: &mut [u8],
        x_off: usize,
        w_off: usize,
        abs_off: usize,
        dq_off: usize,
        b_off: usize,
        m: usize,
        out_features: usize,
        in_features: usize,
        block_size: usize,
        dq_block_size: usize,
        per_row_layout: bool,
        dtype_code: i32,
    ) {
        if block_size == 0 || (dq_scales.is_some() && dq_block_size == 0) {
            return;
        }
        let packed_k = in_features.div_ceil(2);
        let groups_per_row = in_features.div_ceil(block_size);
        for row in 0..m {
            let x_base = x_off + row * in_features;
            for o in 0..out_features {
                let mut acc = 0.0f32;
                for k in 0..in_features {
                    let (nibble, s) = if per_row_layout {
                        let byte = w_packed
                            .get(w_off + o * packed_k + (k >> 1))
                            .copied()
                            .unwrap_or(0);
                        let nib = if (k & 1) == 0 {
                            byte & 0x0F
                        } else {
                            (byte >> 4) & 0x0F
                        };
                        let sc =
                            read_f32_le(absmax, abs_off + o * groups_per_row + (k / block_size));
                        (nib, sc)
                    } else {
                        let flat = o * in_features + k;
                        let byte = w_packed.get(w_off + (flat >> 1)).copied().unwrap_or(0);
                        let nib = if (flat & 1) == 0 {
                            byte & 0x0F
                        } else {
                            (byte >> 4) & 0x0F
                        };
                        let blk = flat / block_size;
                        let sc = if let Some(dq) = dq_scales {
                            let q_abs = f32::from(absmax.get(abs_off + blk).copied().unwrap_or(0));
                            q_abs * read_f32_le(dq, dq_off + (blk / dq_block_size))
                        } else {
                            read_f32_le(absmax, abs_off + blk)
                        };
                        (nib, sc)
                    };
                    let w_hat = NF4_CODEBOOK[(nibble & 0x0F) as usize] * s;
                    acc += load_float_elem(x, x_base + k, dtype_code) * w_hat;
                }
                if let Some(bb) = bias {
                    acc += load_float_elem(bb, b_off + o, dtype_code);
                }
                store_float_elem(out, row * out_features + o, dtype_code, acc);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn eval_fake_quantize_per_tensor(
        x: &[u8],
        out: &mut [u8],
        mut mask_out: Option<&mut [u8]>,
        x_off: usize,
        n: usize,
        scale: f32,
        zero_point: i32,
        quant_min: i32,
        quant_max: i32,
        dtype_code: i32,
    ) {
        let qmin = quant_min as f32;
        let qmax = quant_max as f32;
        let zp = zero_point as f32;
        for i in 0..n {
            let v = load_float_elem(x, x_off + i, dtype_code);
            let q = (v / scale).round_ties_even() + zp;
            let in_range = u8::from(q >= qmin && q <= qmax);
            let qc = q.clamp(qmin, qmax);
            let dq = (qc - zp) * scale;
            store_float_elem(out, i, dtype_code, dq);
            if let Some(ref mut mb) = mask_out {
                if let Some(slot) = mb.get_mut(i) {
                    *slot = in_range;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn eval_cdist(
        x1: &[u8],
        x2: &[u8],
        out: &mut [u8],
        x1_off: usize,
        x2_off: usize,
        batch: usize,
        n1: usize,
        n2: usize,
        d: usize,
        p: f32,
        dtype_code: i32,
    ) {
        for b in 0..batch {
            for i in 0..n1 {
                let r1 = x1_off + (b * n1 + i) * d;
                for j in 0..n2 {
                    let r2 = x2_off + (b * n2 + j) * d;
                    let dist = if p == 0.0 {
                        let mut cnt = 0.0f32;
                        for k in 0..d {
                            let diff = (load_float_elem(x1, r1 + k, dtype_code)
                                - load_float_elem(x2, r2 + k, dtype_code))
                            .abs();
                            if diff.is_nan() {
                                cnt = diff;
                                break;
                            }
                            if diff != 0.0 {
                                cnt += 1.0;
                            }
                        }
                        cnt
                    } else if p == 1.0 {
                        let mut acc = 0.0f32;
                        for k in 0..d {
                            acc += (load_float_elem(x1, r1 + k, dtype_code)
                                - load_float_elem(x2, r2 + k, dtype_code))
                            .abs();
                        }
                        acc
                    } else if p.is_infinite() && p > 0.0 {
                        let mut best = 0.0f32;
                        for k in 0..d {
                            let diff = (load_float_elem(x1, r1 + k, dtype_code)
                                - load_float_elem(x2, r2 + k, dtype_code))
                            .abs();
                            if diff.is_nan() || (!best.is_nan() && diff > best) {
                                best = diff;
                            }
                        }
                        best
                    } else {
                        let mut max_abs = 0.0f32;
                        let mut has_nan = false;
                        for k in 0..d {
                            let diff = (load_float_elem(x1, r1 + k, dtype_code)
                                - load_float_elem(x2, r2 + k, dtype_code))
                            .abs();
                            if diff.is_nan() {
                                has_nan = true;
                                break;
                            }
                            if diff > max_abs {
                                max_abs = diff;
                            }
                        }
                        if has_nan {
                            f32::NAN
                        } else if max_abs == 0.0 || max_abs.is_infinite() {
                            max_abs
                        } else if p == 2.0 {
                            let mut acc = 0.0f32;
                            for k in 0..d {
                                let sc = (load_float_elem(x1, r1 + k, dtype_code)
                                    - load_float_elem(x2, r2 + k, dtype_code))
                                .abs()
                                    / max_abs;
                                acc += sc * sc;
                            }
                            max_abs * acc.sqrt()
                        } else {
                            let mut acc = 0.0f32;
                            for k in 0..d {
                                let sc = (load_float_elem(x1, r1 + k, dtype_code)
                                    - load_float_elem(x2, r2 + k, dtype_code))
                                .abs()
                                    / max_abs;
                                acc += sc.powf(p);
                            }
                            max_abs * acc.powf(1.0 / p)
                        }
                    };
                    store_float_elem(out, (b * n1 + i) * n2 + j, dtype_code, dist);
                }
            }
        }
    }

    pub(crate) fn eval_cuda_special_unary(
        x: &[u8],
        out: &mut [u8],
        x_off: usize,
        n: usize,
        op_code: u32,
        param: f32,
        dtype_code: i32,
    ) {
        for i in 0..n {
            let v = load_float_elem(x, x_off + i, dtype_code);
            let v64 = f64::from(v);
            let r = match op_code {
                0 => erf_f64(v64) as f32,
                1 => erfc_f64(v64) as f32,
                3 => v.exp2(),
                4 => v.log2(),
                5 => v.log10(),
                6 => v.exp_m1(),
                7 => v.ln_1p(),
                8 => lgamma_f64(v64) as f32,
                9 => digamma_f64(v64) as f32,
                10 => {
                    let z = if param >= 0.0 && !v.is_nan() {
                        v.clamp(param, 1.0 - param)
                    } else {
                        v
                    };
                    (z / (1.0 - z)).ln()
                }
                11 => (1.0 / (1.0 + (-v64).exp())) as f32,
                12 => {
                    if v == 0.0 {
                        1.0
                    } else {
                        let px = std::f64::consts::PI * v64;
                        (px.sin() / px) as f32
                    }
                }
                13 => ndtr_f64(v64) as f32,
                15 => bessel_j0_f64(v64) as f32,
                16 => bessel_j1_f64(v64) as f32,
                17 => i0_f64(v64) as f32,
                18 => i1_f64(v64) as f32,
                19 => {
                    if v.is_nan() {
                        v
                    } else if v > 0.0 {
                        -v * v.ln()
                    } else if v == 0.0 {
                        0.0
                    } else {
                        f32::NEG_INFINITY
                    }
                }
                _ => v,
            };
            store_float_elem(out, i, dtype_code, r);
        }
    }

    pub(crate) fn eval_rocm_special_unary(
        x: &[u8],
        out: &mut [u8],
        n: usize,
        op_code: u32,
        dtype_code: i32,
    ) {
        for i in 0..n {
            let v = load_float_elem(x, i, dtype_code);
            let v64 = f64::from(v);
            let r = match op_code {
                0 => lgamma_f64(v64) as f32,
                1 => digamma_f64(v64) as f32,
                2 => erf_f64(v64) as f32,
                3 => erfc_f64(v64) as f32,
                4 => ndtr_f64(v64) as f32,
                5 => i0_f64(v64) as f32,
                6 => {
                    let px = std::f64::consts::PI * v64;
                    if px.abs() < 1.0e-6 {
                        1.0
                    } else {
                        (px.sin() / px) as f32
                    }
                }
                7 => {
                    if v.is_nan() {
                        v
                    } else if v > 0.0 {
                        -v * v.ln()
                    } else if v == 0.0 {
                        0.0
                    } else {
                        f32::NEG_INFINITY
                    }
                }
                8 => (v / (1.0 - v)).ln(),
                9 => v.exp2(),
                10 => v.log2(),
                11 => v.log10(),
                12 => v.tan(),
                13 => v.asinh(),
                14 => v.acosh(),
                15 => v.atanh(),
                16 => v.cbrt(),
                _ => v,
            };
            store_float_elem(out, i, dtype_code, r);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn eval_cuda_special_binary(
        a: &[u8],
        b: &[u8],
        out: &mut [u8],
        a_off: usize,
        b_off: usize,
        n: usize,
        op_code: u32,
        dtype_code: i32,
    ) {
        for i in 0..n {
            let x = load_float_elem(a, a_off + i, dtype_code);
            let y = load_float_elem(b, b_off + i, dtype_code);
            let r = match op_code {
                0 => {
                    if x == 0.0 && !y.is_nan() {
                        0.0
                    } else {
                        x * y.ln()
                    }
                }
                1 => {
                    if x == 0.0 && !y.is_nan() {
                        0.0
                    } else {
                        x * y.ln_1p()
                    }
                }
                2 => {
                    if x.is_nan() || y.is_nan() {
                        f32::NAN
                    } else {
                        let hi = x.max(y);
                        let lo = x.min(y);
                        if hi.is_infinite() {
                            hi
                        } else {
                            hi + (lo - hi).exp().ln_1p()
                        }
                    }
                }
                3 => {
                    if x.is_nan() || y.is_nan() {
                        f32::NAN
                    } else {
                        let hi = x.max(y);
                        let lo = x.min(y);
                        if hi.is_infinite() {
                            hi
                        } else {
                            hi + (1.0 + (lo - hi).exp2()).log2()
                        }
                    }
                }
                4 => x.hypot(y),
                5 => x.atan2(y),
                6 => x.powf(y),
                8 => x.copysign(y),
                9 => x % y,
                _ => x + y,
            };
            store_float_elem(out, i, dtype_code, r);
        }
    }

    pub(crate) fn eval_rocm_special_binary(
        a: &[u8],
        b: &[u8],
        out: &mut [u8],
        n: usize,
        op_code: u32,
        dtype_code: i32,
    ) {
        for i in 0..n {
            let x = load_float_elem(a, i, dtype_code);
            let y = load_float_elem(b, i, dtype_code);
            let r = match op_code {
                0 => x.atan2(y),
                1 => x.hypot(y),
                2 => x.powf(y),
                3 => x.copysign(y),
                4 => x % y,
                5 => {
                    let q = (x / y).round_ties_even();
                    x - q * y
                }
                6 => {
                    if x == 0.0 && !y.is_nan() {
                        0.0
                    } else {
                        x * y.ln()
                    }
                }
                7 => {
                    if x == 0.0 && !y.is_nan() {
                        0.0
                    } else {
                        x * y.ln_1p()
                    }
                }
                8 => {
                    if x.is_nan() || y.is_nan() {
                        f32::NAN
                    } else {
                        let hi = x.max(y);
                        let lo = x.min(y);
                        if hi.is_infinite() {
                            hi
                        } else {
                            hi + (lo - hi).exp().ln_1p()
                        }
                    }
                }
                9 => {
                    if x.is_nan() || y.is_nan() {
                        f32::NAN
                    } else {
                        let hi = x.max(y);
                        let lo = x.min(y);
                        if hi.is_infinite() {
                            hi
                        } else {
                            hi + (1.0 + (lo - hi).exp2()).log2()
                        }
                    }
                }
                _ => x + y,
            };
            store_float_elem(out, i, dtype_code, r);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn eval_bitwise_int(
        a: &[u8],
        b: Option<&[u8]>,
        out: &mut [u8],
        a_off: usize,
        b_off: usize,
        n: usize,
        op_code: u32,
        int_dtype_code: i32,
    ) {
        for i in 0..n {
            match int_dtype_code {
                0 => {
                    let s_a = (a_off + i) * 4;
                    let s_b = (b_off + i) * 4;
                    let av = a
                        .get(s_a..s_a + 4)
                        .map_or(0, |sl| i32::from_le_bytes([sl[0], sl[1], sl[2], sl[3]]));
                    let bv = b
                        .and_then(|bb| bb.get(s_b..s_b + 4))
                        .map_or(0, |sl| i32::from_le_bytes([sl[0], sl[1], sl[2], sl[3]]));
                    let r = match op_code {
                        0 => av & bv,
                        1 => av | bv,
                        2 => av ^ bv,
                        3 => !av,
                        4 => {
                            let sh = bv as u32;
                            if sh < 32 {
                                ((av as u32) << sh) as i32
                            } else {
                                0
                            }
                        }
                        _ => {
                            let sh = bv as u32;
                            if sh < 32 {
                                av >> sh
                            } else if av < 0 {
                                -1
                            } else {
                                0
                            }
                        }
                    };
                    write_i32_le(out, i, r);
                }
                1 => {
                    let s_a = (a_off + i) * 8;
                    let s_b = (b_off + i) * 8;
                    let av = a.get(s_a..s_a + 8).map_or(0i64, |sl| {
                        i64::from_le_bytes([sl[0], sl[1], sl[2], sl[3], sl[4], sl[5], sl[6], sl[7]])
                    });
                    let bv = b.and_then(|bb| bb.get(s_b..s_b + 8)).map_or(0i64, |sl| {
                        i64::from_le_bytes([sl[0], sl[1], sl[2], sl[3], sl[4], sl[5], sl[6], sl[7]])
                    });
                    let r = match op_code {
                        0 => av & bv,
                        1 => av | bv,
                        2 => av ^ bv,
                        3 => !av,
                        4 => {
                            if (0..64).contains(&bv) {
                                ((av as u64) << (bv as u32)) as i64
                            } else {
                                0
                            }
                        }
                        5 => {
                            if (0..64).contains(&bv) {
                                av >> (bv as u32)
                            } else if av < 0 {
                                -1
                            } else {
                                0
                            }
                        }
                        6 => {
                            if (0..64).contains(&bv) {
                                ((av as u64) >> (bv as u32)) as i64
                            } else {
                                0
                            }
                        }
                        _ => av,
                    };
                    let s_o = i * 8;
                    if let Some(dst) = out.get_mut(s_o..s_o + 8) {
                        dst.copy_from_slice(&r.to_le_bytes());
                    }
                }
                2 => {
                    let av = a.get(a_off + i).copied().unwrap_or(0) as i8;
                    let bv = b.and_then(|bb| bb.get(b_off + i)).copied().unwrap_or(0) as i8;
                    let r = match op_code {
                        0 => av & bv,
                        1 => av | bv,
                        2 => av ^ bv,
                        3 => !av,
                        4 => {
                            let sh = u32::from(bv as u8);
                            if sh < 8 {
                                ((av as u8) << sh) as i8
                            } else {
                                0
                            }
                        }
                        _ => {
                            let sh = u32::from(bv as u8);
                            if sh < 8 {
                                av >> sh
                            } else if av < 0 {
                                -1
                            } else {
                                0
                            }
                        }
                    };
                    if let Some(dst) = out.get_mut(i) {
                        *dst = r as u8;
                    }
                }
                3 => {
                    let av = a.get(a_off + i).copied().unwrap_or(0);
                    let bv = b.and_then(|bb| bb.get(b_off + i)).copied().unwrap_or(0);
                    let r = match op_code {
                        0 => av & bv,
                        1 => av | bv,
                        2 => av ^ bv,
                        3 => !av,
                        4 => {
                            let sh = u32::from(bv);
                            if sh < 8 {
                                av << sh
                            } else {
                                0
                            }
                        }
                        _ => {
                            let sh = u32::from(bv);
                            if sh < 8 {
                                av >> sh
                            } else {
                                0
                            }
                        }
                    };
                    if let Some(dst) = out.get_mut(i) {
                        *dst = r;
                    }
                }
                _ => {
                    let av = u8::from(a.get(a_off + i).copied().unwrap_or(0) != 0);
                    let bv =
                        u8::from(b.and_then(|bb| bb.get(b_off + i)).copied().unwrap_or(0) != 0);
                    let r = match op_code {
                        0 => av & bv,
                        1 => av | bv,
                        2 => av ^ bv,
                        3 => u8::from(av == 0),
                        _ => 0,
                    };
                    if let Some(dst) = out.get_mut(i) {
                        *dst = r;
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn eval_searchsorted(
        sorted: &[u8],
        values: &[u8],
        out: &mut [u8],
        sorted_off: usize,
        values_off: usize,
        num_rows: usize,
        sorted_rows: usize,
        sorted_len: usize,
        values_per_row: usize,
        right: bool,
        dtype_code: i32,
    ) {
        let total = num_rows.saturating_mul(values_per_row);
        if values_per_row == 0 {
            return;
        }
        for gid in 0..total {
            let row = gid / values_per_row;
            let s_row = if sorted_rows == 1 { 0 } else { row };
            let s_base = sorted_off + s_row * sorted_len;
            let q = load_float_elem(values, values_off + gid, dtype_code);
            if q.is_nan() {
                write_i32_le(out, gid, sorted_len as i32);
                continue;
            }
            let mut lo = 0usize;
            let mut hi = sorted_len;
            while lo < hi {
                let mid = lo + ((hi - lo) >> 1);
                let sv = load_float_elem(sorted, s_base + mid, dtype_code);
                let go_right = if right { sv <= q } else { sv < q };
                if go_right {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            write_i32_le(out, gid, lo as i32);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn eval_masked_reduce(
        x: &[u8],
        mask: &[u8],
        out: &mut [u8],
        x_off: usize,
        m_off: usize,
        outer: usize,
        axis: usize,
        inner: usize,
        op_code: u32,
        is_rocm_opcodes: bool,
        dtype_code: i32,
    ) {
        for o in 0..outer {
            for i in 0..inner {
                let slice = o * inner + i;
                let base = o * axis * inner + i;
                let mut count = 0usize;
                let mut sum = 0.0f32;
                let mut prod = 1.0f32;
                let mut mean = 0.0f32;
                let mut m2 = 0.0f32;
                let mut best_max = f32::NEG_INFINITY;
                let mut best_min = f32::INFINITY;
                for a in 0..axis {
                    let pos = base + a * inner;
                    if mask.get(m_off + pos).copied().unwrap_or(0) == 0 {
                        continue;
                    }
                    let v = load_float_elem(x, x_off + pos, dtype_code);
                    count += 1;
                    sum += v;
                    prod *= v;
                    let delta = v - mean;
                    mean += delta / (count as f32);
                    m2 += delta * (v - mean);
                    if count == 1 {
                        best_max = v;
                        best_min = v;
                    } else {
                        if v.is_nan() || (!best_max.is_nan() && v > best_max) {
                            best_max = v;
                        }
                        if v.is_nan() || (!best_min.is_nan() && v < best_min) {
                            best_min = v;
                        }
                    }
                }
                let res = if is_rocm_opcodes {
                    match op_code {
                        0 => sum,
                        1 => {
                            if count > 0 {
                                sum / (count as f32)
                            } else {
                                f32::NAN
                            }
                        }
                        2 => {
                            if count > 0 {
                                best_max
                            } else {
                                f32::NEG_INFINITY
                            }
                        }
                        _ => {
                            if count > 0 {
                                best_min
                            } else {
                                f32::INFINITY
                            }
                        }
                    }
                } else {
                    match op_code {
                        0 => sum,
                        1 => {
                            if count > 0 {
                                sum / (count as f32)
                            } else {
                                f32::NAN
                            }
                        }
                        2 => {
                            if count > 0 {
                                m2 / (count as f32)
                            } else {
                                f32::NAN
                            }
                        }
                        3 => {
                            if count > 0 {
                                best_max
                            } else {
                                f32::NEG_INFINITY
                            }
                        }
                        4 => {
                            if count > 0 {
                                best_min
                            } else {
                                f32::INFINITY
                            }
                        }
                        _ => prod,
                    }
                };
                store_float_elem(out, slice, dtype_code, res);
            }
        }
    }

    #[inline]
    pub(crate) fn dtype17_elem_bytes(dt: i32) -> usize {
        DType::from_u8(dt as u8).map_or(1, DType::byte_size)
    }

    #[inline]
    fn dt17_is_float(dt: i32) -> bool {
        matches!(dt, 0 | 1 | 2 | 8 | 9 | 10)
    }

    #[inline]
    fn dt17_is_complex(dt: i32) -> bool {
        matches!(dt, 11 | 12)
    }

    #[inline]
    fn dt17_is_unsigned(dt: i32) -> bool {
        matches!(dt, 5 | 14 | 15 | 16)
    }

    #[inline]
    fn dt17_load_real_f64(buf: &[u8], idx: usize, dt: i32) -> f64 {
        match dt {
            0 => f64::from(read_f32_le(buf, idx)),
            1 => {
                let s = idx.saturating_mul(2);
                buf.get(s..s + 2).map_or(0.0, |b| {
                    f64::from(DType::f16_bits_to_f32(u16::from_le_bytes([b[0], b[1]])))
                })
            }
            2 => {
                let s = idx.saturating_mul(2);
                buf.get(s..s + 2).map_or(0.0, |b| {
                    f64::from(DType::bf16_bits_to_f32(u16::from_le_bytes([b[0], b[1]])))
                })
            }
            3 => {
                let s = idx.saturating_mul(4);
                buf.get(s..s + 4).map_or(0.0, |b| {
                    f64::from(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                })
            }
            4 => buf.get(idx).map_or(0.0, |&b| f64::from(b as i8)),
            5 => buf.get(idx).map_or(0.0, |&b| f64::from(b)),
            6 => buf
                .get(idx)
                .map_or(0.0, |&b| if b != 0 { 1.0 } else { 0.0 }),
            7 => {
                let s = idx.saturating_mul(8);
                buf.get(s..s + 8).map_or(0.0, |b| {
                    i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as f64
                })
            }
            8 => {
                let s = idx.saturating_mul(8);
                buf.get(s..s + 8).map_or(0.0, |b| {
                    f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
                })
            }
            9 => buf
                .get(idx)
                .map_or(0.0, |&b| f64::from(DType::f8e4m3fn_bits_to_f32(b))),
            10 => buf
                .get(idx)
                .map_or(0.0, |&b| f64::from(DType::f8e5m2_bits_to_f32(b))),
            11 => f64::from(read_f32_le(buf, idx.saturating_mul(2))),
            12 => {
                let s = idx.saturating_mul(16);
                buf.get(s..s + 8).map_or(0.0, |b| {
                    f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
                })
            }
            13 => {
                let s = idx.saturating_mul(2);
                buf.get(s..s + 2)
                    .map_or(0.0, |b| f64::from(i16::from_le_bytes([b[0], b[1]])))
            }
            14 => {
                let s = idx.saturating_mul(2);
                buf.get(s..s + 2)
                    .map_or(0.0, |b| f64::from(u16::from_le_bytes([b[0], b[1]])))
            }
            15 => {
                let s = idx.saturating_mul(4);
                buf.get(s..s + 4).map_or(0.0, |b| {
                    f64::from(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                })
            }
            16 => {
                let s = idx.saturating_mul(8);
                buf.get(s..s + 8).map_or(0.0, |b| {
                    u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as f64
                })
            }
            _ => 0.0,
        }
    }

    #[inline]
    fn dt17_load_imag_f64(buf: &[u8], idx: usize, dt: i32) -> f64 {
        match dt {
            11 => f64::from(read_f32_le(buf, idx.saturating_mul(2).saturating_add(1))),
            12 => {
                let s = idx.saturating_mul(16).saturating_add(8);
                buf.get(s..s + 8).map_or(0.0, |b| {
                    f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
                })
            }
            _ => 0.0,
        }
    }

    #[inline]
    fn dt17_load_i64(buf: &[u8], idx: usize, dt: i32) -> i64 {
        match dt {
            3 => {
                let s = idx.saturating_mul(4);
                buf.get(s..s + 4).map_or(0, |b| {
                    i64::from(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                })
            }
            4 => buf.get(idx).map_or(0, |&b| i64::from(b as i8)),
            5 => buf.get(idx).map_or(0, |&b| i64::from(b)),
            6 => buf.get(idx).map_or(0, |&b| i64::from(b != 0)),
            7 => {
                let s = idx.saturating_mul(8);
                buf.get(s..s + 8).map_or(0, |b| {
                    i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
                })
            }
            13 => {
                let s = idx.saturating_mul(2);
                buf.get(s..s + 2)
                    .map_or(0, |b| i64::from(i16::from_le_bytes([b[0], b[1]])))
            }
            14 => {
                let s = idx.saturating_mul(2);
                buf.get(s..s + 2)
                    .map_or(0, |b| i64::from(u16::from_le_bytes([b[0], b[1]])))
            }
            15 => {
                let s = idx.saturating_mul(4);
                buf.get(s..s + 4).map_or(0, |b| {
                    i64::from(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                })
            }
            16 => {
                let s = idx.saturating_mul(8);
                buf.get(s..s + 8).map_or(0, |b| {
                    u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as i64
                })
            }
            _ => dt17_load_real_f64(buf, idx, dt) as i64,
        }
    }

    #[inline]
    fn dt17_load_u64(buf: &[u8], idx: usize, dt: i32) -> u64 {
        match dt {
            3 => dt17_load_i64(buf, idx, dt) as u64,
            4 => dt17_load_i64(buf, idx, dt) as u64,
            5 => buf.get(idx).map_or(0, |&b| u64::from(b)),
            6 => buf.get(idx).map_or(0, |&b| u64::from(b != 0)),
            7 => dt17_load_i64(buf, idx, dt) as u64,
            13 => dt17_load_i64(buf, idx, dt) as u64,
            14 => {
                let s = idx.saturating_mul(2);
                buf.get(s..s + 2)
                    .map_or(0, |b| u64::from(u16::from_le_bytes([b[0], b[1]])))
            }
            15 => {
                let s = idx.saturating_mul(4);
                buf.get(s..s + 4).map_or(0, |b| {
                    u64::from(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                })
            }
            16 => {
                let s = idx.saturating_mul(8);
                buf.get(s..s + 8).map_or(0, |b| {
                    u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
                })
            }
            _ => dt17_load_real_f64(buf, idx, dt) as u64,
        }
    }

    #[inline]
    fn dt17_store_complex(buf: &mut [u8], idx: usize, dt: i32, re: f64, im: f64) {
        match dt {
            11 => {
                write_f32_le(buf, idx.saturating_mul(2), re as f32);
                write_f32_le(buf, idx.saturating_mul(2).saturating_add(1), im as f32);
            }
            12 => {
                let s = idx.saturating_mul(16);
                if let Some(dst) = buf.get_mut(s..s + 16) {
                    dst[0..8].copy_from_slice(&re.to_le_bytes());
                    dst[8..16].copy_from_slice(&im.to_le_bytes());
                }
            }
            _ => {}
        }
    }

    #[inline]
    fn dt17_store_from_f64(buf: &mut [u8], idx: usize, dt: i32, v: f64) {
        match dt {
            0 => write_f32_le(buf, idx, v as f32),
            1 => {
                let s = idx.saturating_mul(2);
                if let Some(dst) = buf.get_mut(s..s + 2) {
                    dst.copy_from_slice(&DType::f32_to_f16_bits(v as f32).to_le_bytes());
                }
            }
            2 => {
                let s = idx.saturating_mul(2);
                if let Some(dst) = buf.get_mut(s..s + 2) {
                    dst.copy_from_slice(&DType::f32_to_bf16_bits(v as f32).to_le_bytes());
                }
            }
            3 => write_i32_le(buf, idx, v as i32),
            4 => {
                if let Some(dst) = buf.get_mut(idx) {
                    *dst = (v as i8) as u8;
                }
            }
            5 => {
                if let Some(dst) = buf.get_mut(idx) {
                    *dst = v as u8;
                }
            }
            6 => {
                if let Some(dst) = buf.get_mut(idx) {
                    *dst = u8::from(v != 0.0);
                }
            }
            7 => {
                let s = idx.saturating_mul(8);
                if let Some(dst) = buf.get_mut(s..s + 8) {
                    dst.copy_from_slice(&(v as i64).to_le_bytes());
                }
            }
            8 => {
                let s = idx.saturating_mul(8);
                if let Some(dst) = buf.get_mut(s..s + 8) {
                    dst.copy_from_slice(&v.to_le_bytes());
                }
            }
            9 => {
                if let Some(dst) = buf.get_mut(idx) {
                    *dst = DType::f32_to_f8e4m3fn_bits(v as f32);
                }
            }
            10 => {
                if let Some(dst) = buf.get_mut(idx) {
                    *dst = DType::f32_to_f8e5m2_bits(v as f32);
                }
            }
            11 => dt17_store_complex(buf, idx, 11, v, 0.0),
            12 => dt17_store_complex(buf, idx, 12, v, 0.0),
            13 => {
                let s = idx.saturating_mul(2);
                if let Some(dst) = buf.get_mut(s..s + 2) {
                    dst.copy_from_slice(&(v as i16).to_le_bytes());
                }
            }
            14 => {
                let s = idx.saturating_mul(2);
                if let Some(dst) = buf.get_mut(s..s + 2) {
                    dst.copy_from_slice(&(v as u16).to_le_bytes());
                }
            }
            15 => {
                let s = idx.saturating_mul(4);
                if let Some(dst) = buf.get_mut(s..s + 4) {
                    dst.copy_from_slice(&(v as u32).to_le_bytes());
                }
            }
            16 => {
                let s = idx.saturating_mul(8);
                if let Some(dst) = buf.get_mut(s..s + 8) {
                    dst.copy_from_slice(&(v as u64).to_le_bytes());
                }
            }
            _ => {}
        }
    }

    #[inline]
    fn dt17_store_from_i64(buf: &mut [u8], idx: usize, dt: i32, v: i64) {
        match dt {
            3 => write_i32_le(buf, idx, v as i32),
            4 => {
                if let Some(dst) = buf.get_mut(idx) {
                    *dst = (v as i8) as u8;
                }
            }
            5 => {
                if let Some(dst) = buf.get_mut(idx) {
                    *dst = v as u8;
                }
            }
            6 => {
                if let Some(dst) = buf.get_mut(idx) {
                    *dst = u8::from(v != 0);
                }
            }
            7 => {
                let s = idx.saturating_mul(8);
                if let Some(dst) = buf.get_mut(s..s + 8) {
                    dst.copy_from_slice(&v.to_le_bytes());
                }
            }
            13 => {
                let s = idx.saturating_mul(2);
                if let Some(dst) = buf.get_mut(s..s + 2) {
                    dst.copy_from_slice(&(v as i16).to_le_bytes());
                }
            }
            14 => {
                let s = idx.saturating_mul(2);
                if let Some(dst) = buf.get_mut(s..s + 2) {
                    dst.copy_from_slice(&(v as u16).to_le_bytes());
                }
            }
            15 => {
                let s = idx.saturating_mul(4);
                if let Some(dst) = buf.get_mut(s..s + 4) {
                    dst.copy_from_slice(&(v as u32).to_le_bytes());
                }
            }
            16 => {
                let s = idx.saturating_mul(8);
                if let Some(dst) = buf.get_mut(s..s + 8) {
                    dst.copy_from_slice(&(v as u64).to_le_bytes());
                }
            }
            _ => dt17_store_from_f64(buf, idx, dt, v as f64),
        }
    }

    #[inline]
    fn dt17_store_from_u64(buf: &mut [u8], idx: usize, dt: i32, v: u64) {
        match dt {
            3 => write_i32_le(buf, idx, v as i32),
            4 => {
                if let Some(dst) = buf.get_mut(idx) {
                    *dst = (v as i8) as u8;
                }
            }
            5 => {
                if let Some(dst) = buf.get_mut(idx) {
                    *dst = v as u8;
                }
            }
            6 => {
                if let Some(dst) = buf.get_mut(idx) {
                    *dst = u8::from(v != 0);
                }
            }
            7 => {
                let s = idx.saturating_mul(8);
                if let Some(dst) = buf.get_mut(s..s + 8) {
                    dst.copy_from_slice(&(v as i64).to_le_bytes());
                }
            }
            13 => {
                let s = idx.saturating_mul(2);
                if let Some(dst) = buf.get_mut(s..s + 2) {
                    dst.copy_from_slice(&(v as i16).to_le_bytes());
                }
            }
            14 => {
                let s = idx.saturating_mul(2);
                if let Some(dst) = buf.get_mut(s..s + 2) {
                    dst.copy_from_slice(&(v as u16).to_le_bytes());
                }
            }
            15 => {
                let s = idx.saturating_mul(4);
                if let Some(dst) = buf.get_mut(s..s + 4) {
                    dst.copy_from_slice(&(v as u32).to_le_bytes());
                }
            }
            16 => {
                let s = idx.saturating_mul(8);
                if let Some(dst) = buf.get_mut(s..s + 8) {
                    dst.copy_from_slice(&v.to_le_bytes());
                }
            }
            _ => dt17_store_from_f64(buf, idx, dt, v as f64),
        }
    }

    #[inline]
    fn read_meta_u64(meta: &[u8], idx: usize) -> usize {
        let s = idx.saturating_mul(8);
        meta.get(s..s + 8).map_or(0, |b| {
            u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as usize
        })
    }

    #[inline]
    fn strided_elem_idx(meta: &[u8], rank: usize, src_off: usize, gid: usize) -> usize {
        if rank == 0 {
            return src_off;
        }
        let mut rem = gid;
        let mut s_idx = src_off;
        for d in (0..rank).rev() {
            let dim_d = read_meta_u64(meta, d).max(1);
            let coord = rem % dim_d;
            rem /= dim_d;
            let stride_d = read_meta_u64(meta, rank + d);
            s_idx = s_idx.saturating_add(coord.saturating_mul(stride_d));
        }
        s_idx
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn eval_cast_dtype17(
        src: &[u8],
        dst: &mut [u8],
        meta: Option<&[u8]>,
        src_off: usize,
        n: usize,
        rank: usize,
        is_contig: bool,
        src_dt: i32,
        dst_dt: i32,
    ) {
        for gid in 0..n {
            let s_idx = if is_contig {
                src_off.saturating_add(gid)
            } else {
                strided_elem_idx(meta.unwrap_or(&[]), rank, src_off, gid)
            };
            if dt17_is_complex(src_dt) {
                let re = dt17_load_real_f64(src, s_idx, src_dt);
                let im = dt17_load_imag_f64(src, s_idx, src_dt);
                if dt17_is_complex(dst_dt) {
                    dt17_store_complex(dst, gid, dst_dt, re, im);
                } else if dst_dt == 6 {
                    if let Some(slot) = dst.get_mut(gid) {
                        *slot = u8::from(re != 0.0 || im != 0.0);
                    }
                } else {
                    dt17_store_from_f64(dst, gid, dst_dt, re);
                }
            } else if dt17_is_float(src_dt) {
                let v = dt17_load_real_f64(src, s_idx, src_dt);
                dt17_store_from_f64(dst, gid, dst_dt, v);
            } else if dt17_is_unsigned(src_dt) {
                let v = dt17_load_u64(src, s_idx, src_dt);
                dt17_store_from_u64(dst, gid, dst_dt, v);
            } else {
                let v = dt17_load_i64(src, s_idx, src_dt);
                dt17_store_from_i64(dst, gid, dst_dt, v);
            }
        }
    }

    pub(crate) fn eval_contiguous_copy17(
        src: &[u8],
        dst: &mut [u8],
        meta: Option<&[u8]>,
        src_off: usize,
        n: usize,
        rank: usize,
        elem_bytes: usize,
    ) {
        let m = meta.unwrap_or(&[]);
        for gid in 0..n {
            let s_idx = strided_elem_idx(m, rank, src_off, gid);
            let sb = s_idx.saturating_mul(elem_bytes);
            let db = gid.saturating_mul(elem_bytes);
            if let (Some(src_sl), Some(dst_sl)) = (
                src.get(sb..sb + elem_bytes),
                dst.get_mut(db..db + elem_bytes),
            ) {
                dst_sl.copy_from_slice(src_sl);
            }
        }
    }

    pub(crate) fn eval_int17_unary(
        x: &[u8],
        out: &mut [u8],
        x_off: usize,
        n: usize,
        op_code: u32,
        dt17: i32,
    ) {
        let is_u = dt17_is_unsigned(dt17);
        for gid in 0..n {
            if is_u {
                let v = dt17_load_u64(x, x_off + gid, dt17);
                let r = match op_code {
                    0 => 0u64.wrapping_sub(v),
                    1 | 8 => v,
                    13 => v.wrapping_mul(v),
                    28 => u64::from(v > 0),
                    _ => v,
                };
                dt17_store_from_u64(out, gid, dt17, r);
            } else {
                let v = dt17_load_i64(x, x_off + gid, dt17);
                let r = match op_code {
                    0 => v.wrapping_neg(),
                    1 => v.wrapping_abs(),
                    8 => v.max(0),
                    13 => v.wrapping_mul(v),
                    28 => v.signum(),
                    _ => v,
                };
                dt17_store_from_i64(out, gid, dt17, r);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn eval_int17_binary(
        a: &[u8],
        b: &[u8],
        out: &mut [u8],
        a_off: usize,
        b_off: usize,
        n: usize,
        op_code: u32,
        dt17: i32,
    ) {
        let is_u = dt17_is_unsigned(dt17);
        for gid in 0..n {
            if is_u {
                let av = dt17_load_u64(a, a_off + gid, dt17);
                let bv = dt17_load_u64(b, b_off + gid, dt17);
                let r = match op_code {
                    0 => av.wrapping_add(bv),
                    1 => av.wrapping_sub(bv),
                    2 => av.wrapping_mul(bv),
                    3 => av.checked_div(bv).unwrap_or(0),
                    4 => av.max(bv),
                    _ => av.min(bv),
                };
                dt17_store_from_u64(out, gid, dt17, r);
            } else {
                let av = dt17_load_i64(a, a_off + gid, dt17);
                let bv = dt17_load_i64(b, b_off + gid, dt17);
                let r = match op_code {
                    0 => av.wrapping_add(bv),
                    1 => av.wrapping_sub(bv),
                    2 => av.wrapping_mul(bv),
                    3 => {
                        if bv == 0 {
                            0
                        } else if av == i64::MIN && bv == -1 {
                            av
                        } else {
                            av / bv
                        }
                    }
                    4 => av.max(bv),
                    _ => av.min(bv),
                };
                dt17_store_from_i64(out, gid, dt17, r);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn eval_int17_bitwise(
        a: &[u8],
        b: Option<&[u8]>,
        out: &mut [u8],
        a_off: usize,
        b_off: usize,
        n: usize,
        op_code: u32,
        dt17: i32,
    ) {
        let bits: u32 = match dt17 {
            4..=6 => 8,
            13 | 14 => 16,
            3 | 15 => 32,
            _ => 64,
        };
        let mask: u64 = if bits == 64 {
            u64::MAX
        } else {
            (1u64 << bits) - 1
        };
        let is_u = dt17_is_unsigned(dt17);
        for gid in 0..n {
            if dt17 == 6 {
                let av = u8::from(a.get(a_off + gid).copied().unwrap_or(0) != 0);
                let bv = u8::from(b.and_then(|bb| bb.get(b_off + gid)).copied().unwrap_or(0) != 0);
                let r = match op_code {
                    0 => av & bv,
                    1 => av | bv,
                    2 => av ^ bv,
                    3 => u8::from(av == 0),
                    _ => 0,
                };
                if let Some(slot) = out.get_mut(gid) {
                    *slot = r;
                }
                continue;
            }
            let au = dt17_load_u64(a, a_off + gid, dt17) & mask;
            let bu = b.map_or(0u64, |bb| dt17_load_u64(bb, b_off + gid, dt17) & mask);
            match op_code {
                0 => dt17_store_from_u64(out, gid, dt17, (au & bu) & mask),
                1 => dt17_store_from_u64(out, gid, dt17, (au | bu) & mask),
                2 => dt17_store_from_u64(out, gid, dt17, (au ^ bu) & mask),
                3 => dt17_store_from_u64(out, gid, dt17, (!au) & mask),
                4 => {
                    let r = if bu < u64::from(bits) {
                        (au << (bu as u32)) & mask
                    } else {
                        0
                    };
                    dt17_store_from_u64(out, gid, dt17, r);
                }
                6 => {
                    let r = if bu < u64::from(bits) {
                        au >> (bu as u32)
                    } else {
                        0
                    };
                    dt17_store_from_u64(out, gid, dt17, r);
                }
                _ if is_u => {
                    let r = if bu < u64::from(bits) {
                        au >> (bu as u32)
                    } else {
                        0
                    };
                    dt17_store_from_u64(out, gid, dt17, r);
                }
                _ => {
                    let ai = dt17_load_i64(a, a_off + gid, dt17);
                    let bi = b.map_or(0i64, |bb| dt17_load_i64(bb, b_off + gid, dt17));
                    let r = if bi >= 0 && bi < i64::from(bits) {
                        ai >> (bi as u32)
                    } else if ai < 0 {
                        -1
                    } else {
                        0
                    };
                    dt17_store_from_i64(out, gid, dt17, r);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn eval_int17_compare(
        a: &[u8],
        b: &[u8],
        out: &mut [u8],
        a_off: usize,
        b_off: usize,
        n: usize,
        cmp_code: u32,
        dt17: i32,
    ) {
        let is_flt = dt17_is_float(dt17);
        let is_u = dt17_is_unsigned(dt17) || dt17 == 6;
        for gid in 0..n {
            let res = if is_flt {
                let av = dt17_load_real_f64(a, a_off + gid, dt17);
                let bv = dt17_load_real_f64(b, b_off + gid, dt17);
                match cmp_code {
                    0 => av == bv,
                    1 => av != bv,
                    2 => av < bv,
                    3 => av <= bv,
                    4 => av > bv,
                    _ => av >= bv,
                }
            } else if is_u {
                let av = dt17_load_u64(a, a_off + gid, dt17);
                let bv = dt17_load_u64(b, b_off + gid, dt17);
                match cmp_code {
                    0 => av == bv,
                    1 => av != bv,
                    2 => av < bv,
                    3 => av <= bv,
                    4 => av > bv,
                    _ => av >= bv,
                }
            } else {
                let av = dt17_load_i64(a, a_off + gid, dt17);
                let bv = dt17_load_i64(b, b_off + gid, dt17);
                match cmp_code {
                    0 => av == bv,
                    1 => av != bv,
                    2 => av < bv,
                    3 => av <= bv,
                    4 => av > bv,
                    _ => av >= bv,
                }
            };
            if let Some(slot) = out.get_mut(gid) {
                *slot = u8::from(res);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn eval_int17_reduce(
        x: &[u8],
        out: &mut [u8],
        x_off: usize,
        outer: usize,
        axis: usize,
        inner: usize,
        op_code: u32,
        in_dt17: i32,
        out_dt17: i32,
    ) {
        let is_u = dt17_is_unsigned(in_dt17);
        for o in 0..outer {
            for inn in 0..inner {
                let gid = o * inner + inn;
                let base = x_off + o * axis * inner + inn;
                if is_u {
                    let mut acc = if op_code == 1 { 1u64 } else { 0u64 };
                    if (op_code == 2 || op_code == 3) && axis > 0 {
                        acc = dt17_load_u64(x, base, in_dt17);
                    }
                    for k in 0..axis {
                        let v = dt17_load_u64(x, base + k * inner, in_dt17);
                        match op_code {
                            0 => acc = acc.wrapping_add(v),
                            1 => acc = acc.wrapping_mul(v),
                            2 => acc = acc.max(v),
                            _ => acc = acc.min(v),
                        }
                    }
                    dt17_store_from_u64(out, gid, out_dt17, acc);
                } else {
                    let mut acc = if op_code == 1 { 1i64 } else { 0i64 };
                    if (op_code == 2 || op_code == 3) && axis > 0 {
                        acc = dt17_load_i64(x, base, in_dt17);
                    }
                    for k in 0..axis {
                        let v = dt17_load_i64(x, base + k * inner, in_dt17);
                        match op_code {
                            0 => acc = acc.wrapping_add(v),
                            1 => acc = acc.wrapping_mul(v),
                            2 => acc = acc.max(v),
                            _ => acc = acc.min(v),
                        }
                    }
                    dt17_store_from_i64(out, gid, out_dt17, acc);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn eval_int17_pred(
        x: &[u8],
        y: Option<&[u8]>,
        out: &mut [u8],
        x_off: usize,
        y_off: usize,
        n: usize,
        op_code: u32,
        param0: f64,
        param1: f64,
        param2: f64,
        dt17: i32,
    ) {
        let is_flt = dt17_is_float(dt17);
        let is_u = dt17_is_unsigned(dt17);
        for gid in 0..n {
            if is_flt {
                let v = dt17_load_real_f64(x, x_off + gid, dt17);
                if op_code == 5 {
                    let r = if v.is_nan() {
                        param0
                    } else if v.is_infinite() {
                        if v > 0.0 {
                            param1
                        } else {
                            param2
                        }
                    } else {
                        v
                    };
                    dt17_store_from_f64(out, gid, dt17, r);
                    continue;
                }
                let res = match op_code {
                    0 => v.is_nan(),
                    1 => v.is_infinite(),
                    2 => v.is_finite(),
                    3 => v.is_infinite() && v > 0.0,
                    4 => v.is_infinite() && v < 0.0,
                    _ => {
                        let w = y.map_or(0.0, |yy| dt17_load_real_f64(yy, y_off + gid, dt17));
                        let eq_nan = param2 != 0.0;
                        if v.is_nan() && w.is_nan() {
                            eq_nan
                        } else if v.is_nan() || w.is_nan() {
                            false
                        } else if v == w {
                            true
                        } else if v.is_infinite() || w.is_infinite() {
                            false
                        } else {
                            (v - w).abs() <= (param1 + param0 * w.abs())
                        }
                    }
                };
                if let Some(slot) = out.get_mut(gid) {
                    *slot = u8::from(res);
                }
            } else if op_code == 5 {
                if is_u {
                    dt17_store_from_u64(out, gid, dt17, dt17_load_u64(x, x_off + gid, dt17));
                } else {
                    dt17_store_from_i64(out, gid, dt17, dt17_load_i64(x, x_off + gid, dt17));
                }
            } else {
                let res = match op_code {
                    2 => true,
                    6 => {
                        let v = dt17_load_real_f64(x, x_off + gid, dt17);
                        let w = y.map_or(0.0, |yy| dt17_load_real_f64(yy, y_off + gid, dt17));
                        (v - w).abs() <= (param1 + param0 * w.abs())
                    }
                    _ => false,
                };
                if let Some(slot) = out.get_mut(gid) {
                    *slot = u8::from(res);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn eval_int17_where(
        cond: &[u8],
        a: &[u8],
        b: &[u8],
        out: &mut [u8],
        c_off: usize,
        a_off: usize,
        b_off: usize,
        n: usize,
        elem_bytes: usize,
    ) {
        for gid in 0..n {
            let take_a = cond.get(c_off + gid).copied().unwrap_or(0) != 0;
            let (src, s_elem) = if take_a {
                (a, a_off + gid)
            } else {
                (b, b_off + gid)
            };
            let sb = s_elem.saturating_mul(elem_bytes);
            let db = gid.saturating_mul(elem_bytes);
            if let (Some(src_sl), Some(dst_sl)) = (
                src.get(sb..sb + elem_bytes),
                out.get_mut(db..db + elem_bytes),
            ) {
                dst_sl.copy_from_slice(src_sl);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn eval_int17_gather(
        x: &[u8],
        index: &[u8],
        out: &mut [u8],
        x_off: usize,
        idx_off: usize,
        outer: usize,
        src_dim: usize,
        idx_dim: usize,
        inner: usize,
        idx_is_i64: bool,
        elem_bytes: usize,
    ) -> bool {
        let total = outer.saturating_mul(idx_dim).saturating_mul(inner);
        let mut oob = false;
        for gid in 0..total {
            let inn = gid % inner;
            let o = (gid / inner) / idx_dim;
            let raw_idx = if idx_is_i64 {
                dt17_load_i64(index, idx_off + gid, 7)
            } else {
                dt17_load_i64(index, idx_off + gid, 3)
            };
            if raw_idx < 0 || (raw_idx as usize) >= src_dim {
                oob = true;
                continue;
            }
            let src_elem = x_off + (o * src_dim + raw_idx as usize) * inner + inn;
            let sb = src_elem.saturating_mul(elem_bytes);
            let db = gid.saturating_mul(elem_bytes);
            if let (Some(src_sl), Some(dst_sl)) =
                (x.get(sb..sb + elem_bytes), out.get_mut(db..db + elem_bytes))
            {
                dst_sl.copy_from_slice(src_sl);
            }
        }
        oob
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn eval_int17_index_select(
        x: &[u8],
        index: &[u8],
        out: &mut [u8],
        x_off: usize,
        idx_off: usize,
        outer: usize,
        src_dim: usize,
        idx_len: usize,
        inner: usize,
        idx_is_i64: bool,
        elem_bytes: usize,
    ) -> bool {
        let total = outer.saturating_mul(idx_len).saturating_mul(inner);
        let mut oob = false;
        for gid in 0..total {
            let inn = gid % inner;
            let tmp = gid / inner;
            let pos = tmp % idx_len;
            let o = tmp / idx_len;
            let raw_idx = if idx_is_i64 {
                dt17_load_i64(index, idx_off + pos, 7)
            } else {
                dt17_load_i64(index, idx_off + pos, 3)
            };
            if raw_idx < 0 || (raw_idx as usize) >= src_dim {
                oob = true;
                continue;
            }
            let src_elem = x_off + (o * src_dim + raw_idx as usize) * inner + inn;
            let sb = src_elem.saturating_mul(elem_bytes);
            let db = gid.saturating_mul(elem_bytes);
            if let (Some(src_sl), Some(dst_sl)) =
                (x.get(sb..sb + elem_bytes), out.get_mut(db..db + elem_bytes))
            {
                dst_sl.copy_from_slice(src_sl);
            }
        }
        oob
    }
}

mod mock_cuda_runtime {
    use std::collections::HashMap;
    use std::ffi::{c_char, c_int, c_uint, c_void, CStr};
    use std::ptr;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex, OnceLock};

    use fire_types::{DType, FireResult};

    use super::mock_math;
    use crate::cuda::driver::{
        CuContext, CuDevice, CuDevicePtr, CuFunction, CuModule, CuResult, CuStream, CublasHandle,
        CublasOperation, CublasStatus, CublasSymbols, CudaRuntimeSymbols, LoadedCublas,
        LoadedCudaDriver, TotalMemFn, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP, CUBLAS_OP_N, CUBLAS_OP_T, CUBLAS_STATUS_SUCCESS,
        CUDA_R_16BF, CUDA_R_16F, CUDA_R_32F, CUDA_SUCCESS,
    };
    use crate::cuda::nvrtc::{
        NvrtcCompiler, NvrtcProgram, NvrtcResult, NvrtcSymbols, NVRTC_SUCCESS,
    };
    use crate::cuda::CudaContext;

    const MOCK_CUDA_MAX_DEVICES: c_int = 1024;
    const MOCK_POISON: u8 = 0xCC;

    static NEXT_VRAM_ADDR: AtomicU64 = AtomicU64::new(0x4000_0000);
    static NEXT_HANDLE: AtomicUsize = AtomicUsize::new(0x8000);
    static LAUNCH_COUNT: AtomicUsize = AtomicUsize::new(0);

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

    /// Reads a typed argument from CUDA `kernel_params[index]`.
    ///
    /// # Safety
    /// `params` must point to an array of at least `index + 1` valid argument pointers matching `T`.
    unsafe fn read_arg<T: Copy>(params: *mut *mut c_void, index: usize) -> Option<T> {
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

    fn clone_vram(ptr: CuDevicePtr) -> Option<Vec<u8>> {
        if ptr == 0 {
            return None;
        }
        vram_table()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&ptr)
            .cloned()
    }

    fn write_vram(ptr: CuDevicePtr, data: &[u8]) {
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

    unsafe extern "system" fn mock_cu_mem_alloc(
        dptr: *mut CuDevicePtr,
        bytesize: usize,
    ) -> CuResult {
        if dptr.is_null() || bytesize == 0 {
            return 1;
        }
        // Interior pointers must identify only one allocation, even for large stacks.
        let Some(span) = (bytesize as u64).checked_next_multiple_of(0x10_0000) else {
            return 1;
        };
        let Ok(addr) = NEXT_VRAM_ADDR.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |a| {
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

    unsafe extern "system" fn mock_cu_memset_d8(
        dst_device: CuDevicePtr,
        uc: u8,
        n: usize,
    ) -> CuResult {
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

    /// Executes real math inside the mock VRAM table for known Fire CUDA kernel names.
    ///
    /// # Safety
    /// `params` must match the ABI of `kernel_name` as constructed by `CudaContext::launch_*`.
    unsafe fn simulate_cuda_kernel(kernel_name: &str, params: *mut *mut c_void) {
        if params.is_null() {
            return;
        }
        match kernel_name {
            "fire_cuda_unary" => {
                // SAFETY: `fire_cuda_unary` passes 6 typed args matching `CudaContext::launch_unary`.
                let (Some(x_ptr), Some(out_ptr), Some(x_off), Some(n), Some(op), Some(dt)) = (unsafe {
                    (
                        read_arg::<u64>(params, 0),
                        read_arg::<u64>(params, 1),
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
            "fire_cuda_binary_dense" => {
                // SAFETY: `fire_cuda_binary_dense` passes 8 typed args.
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
                        read_arg::<u64>(params, 0),
                        read_arg::<u64>(params, 1),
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
            "fire_cuda_matmul_tiled" => {
                // SAFETY: `fire_cuda_matmul_tiled` passes 10 typed args.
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
                        read_arg::<u64>(params, 0),
                        read_arg::<u64>(params, 1),
                        read_arg::<u64>(params, 2),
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
                if let (Some(a), Some(b)) = (clone_vram(a_ptr), clone_vram(b_ptr)) {
                    let out_elems = (batch as usize)
                        .saturating_mul(m as usize)
                        .saturating_mul(n as usize);
                    let mut out = vec![
                        0u8;
                        out_elems
                            .saturating_mul(mock_math::elem_bytes_for_float_code(dt))
                    ];
                    mock_math::eval_matmul_tiled(
                        &a,
                        &b,
                        &mut out,
                        a_off as usize,
                        b_off as usize,
                        batch as usize,
                        m as usize,
                        k as usize,
                        n as usize,
                        dt,
                    );
                    write_vram(c_ptr, &out);
                }
            }
            "fire_cuda_softmax" => {
                // SAFETY: `fire_cuda_softmax` passes 8 typed args.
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
                        read_arg::<u64>(params, 0),
                        read_arg::<u64>(params, 1),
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
                    let total = (outer as usize)
                        .saturating_mul(axis as usize)
                        .saturating_mul(inner as usize);
                    let mut out =
                        vec![0u8; total.saturating_mul(mock_math::elem_bytes_for_float_code(dt))];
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
            "fire_cuda_rms_norm" => {
                // SAFETY: `fire_cuda_rms_norm` passes 10 typed args.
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
                        read_arg::<u64>(params, 0),
                        read_arg::<u64>(params, 1),
                        read_arg::<u64>(params, 2),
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
                    let total = (rows as usize).saturating_mul(dim as usize);
                    let mut out =
                        vec![0u8; total.saturating_mul(mock_math::elem_bytes_for_float_code(dt))];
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
            "fire_cuda_layer_norm_fwd" => {
                // SAFETY: `fire_cuda_layer_norm_fwd` passes 16 typed args.
                let (
                    Some(x_ptr),
                    Some(w_ptr),
                    Some(b_ptr),
                    Some(out_ptr),
                    Some(mean_ptr),
                    Some(rstd_ptr),
                    Some(x_off),
                    Some(w_off),
                    Some(b_off),
                    Some(rows),
                    Some(dim),
                    Some(eps),
                    Some(has_w),
                    Some(has_b),
                    Some(save_stats),
                    Some(dt),
                ) = (unsafe {
                    (
                        read_arg::<u64>(params, 0),
                        read_arg::<u64>(params, 1),
                        read_arg::<u64>(params, 2),
                        read_arg::<u64>(params, 3),
                        read_arg::<u64>(params, 4),
                        read_arg::<u64>(params, 5),
                        read_arg::<u64>(params, 6),
                        read_arg::<u64>(params, 7),
                        read_arg::<u64>(params, 8),
                        read_arg::<u64>(params, 9),
                        read_arg::<u64>(params, 10),
                        read_arg::<f32>(params, 11),
                        read_arg::<i32>(params, 12),
                        read_arg::<i32>(params, 13),
                        read_arg::<i32>(params, 14),
                        read_arg::<i32>(params, 15),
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
                    let mut mean_buf = (save_stats != 0).then(|| vec![0u8; rows_u * 4]);
                    let mut rstd_buf = (save_stats != 0).then(|| vec![0u8; rows_u * 4]);
                    mock_math::eval_layer_norm(
                        &x,
                        w.as_deref(),
                        b.as_deref(),
                        &mut out,
                        mean_buf.as_deref_mut(),
                        rstd_buf.as_deref_mut(),
                        x_off as usize,
                        w_off as usize,
                        b_off as usize,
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
            "fire_cuda_reduce_axis" => {
                // SAFETY: `fire_cuda_reduce_axis` passes 8 typed args.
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
                        read_arg::<u64>(params, 0),
                        read_arg::<u64>(params, 1),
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
            "fire_cuda_int4_linear" => {
                // SAFETY: `fire_cuda_int4_linear` passes 20 typed args.
                let (
                    Some(x_ptr),
                    Some(w_ptr),
                    Some(s_ptr),
                    Some(z_ptr),
                    Some(b_ptr),
                    Some(out_ptr),
                    Some(x_off),
                    Some(w_off),
                    Some(s_off),
                    Some(z_off),
                    Some(b_off),
                    Some(m),
                    Some(out_f),
                    Some(in_f),
                    Some(packed_cols),
                    Some(group_size),
                    Some(num_groups),
                    Some(has_zeros),
                    Some(has_bias),
                    Some(dt),
                ) = (unsafe {
                    (
                        read_arg::<u64>(params, 0),
                        read_arg::<u64>(params, 1),
                        read_arg::<u64>(params, 2),
                        read_arg::<u64>(params, 3),
                        read_arg::<u64>(params, 4),
                        read_arg::<u64>(params, 5),
                        read_arg::<u64>(params, 6),
                        read_arg::<u64>(params, 7),
                        read_arg::<u64>(params, 8),
                        read_arg::<u64>(params, 9),
                        read_arg::<u64>(params, 10),
                        read_arg::<u32>(params, 11),
                        read_arg::<u32>(params, 12),
                        read_arg::<u32>(params, 13),
                        read_arg::<u32>(params, 14),
                        read_arg::<u32>(params, 15),
                        read_arg::<u32>(params, 16),
                        read_arg::<i32>(params, 17),
                        read_arg::<i32>(params, 18),
                        read_arg::<i32>(params, 19),
                    )
                })
                else {
                    return;
                };
                if let (Some(x), Some(w), Some(s)) =
                    (clone_vram(x_ptr), clone_vram(w_ptr), clone_vram(s_ptr))
                {
                    let z = if has_zeros != 0 {
                        clone_vram(z_ptr)
                    } else {
                        None
                    };
                    let b = if has_bias != 0 {
                        clone_vram(b_ptr)
                    } else {
                        None
                    };
                    let out_elems = (m as usize).saturating_mul(out_f as usize);
                    let mut out = vec![
                        0u8;
                        out_elems
                            .saturating_mul(mock_math::elem_bytes_for_float_code(dt))
                    ];
                    mock_math::eval_int4_linear(
                        &x,
                        &w,
                        &s,
                        z.as_deref(),
                        None,
                        b.as_deref(),
                        &mut out,
                        x_off as usize,
                        w_off as usize,
                        s_off as usize,
                        z_off as usize,
                        b_off as usize,
                        m as usize,
                        out_f as usize,
                        in_f as usize,
                        packed_cols as usize,
                        group_size as usize,
                        num_groups as usize,
                        dt,
                    );
                    write_vram(out_ptr, &out);
                }
            }
            "fire_cuda_nf4_linear" => {
                // SAFETY: `fire_cuda_nf4_linear` passes 19 typed args.
                let (
                    Some(x_ptr),
                    Some(w_ptr),
                    Some(abs_ptr),
                    Some(dq_ptr),
                    Some(b_ptr),
                    Some(out_ptr),
                    Some(x_off),
                    Some(w_off),
                    Some(abs_off),
                    Some(dq_off),
                    Some(b_off),
                    Some(m),
                    Some(out_f),
                    Some(in_f),
                    Some(blk),
                    Some(dq_blk),
                    Some(has_dq),
                    Some(has_bias),
                    Some(dt),
                ) = (unsafe {
                    (
                        read_arg::<u64>(params, 0),
                        read_arg::<u64>(params, 1),
                        read_arg::<u64>(params, 2),
                        read_arg::<u64>(params, 3),
                        read_arg::<u64>(params, 4),
                        read_arg::<u64>(params, 5),
                        read_arg::<u64>(params, 6),
                        read_arg::<u64>(params, 7),
                        read_arg::<u64>(params, 8),
                        read_arg::<u64>(params, 9),
                        read_arg::<u64>(params, 10),
                        read_arg::<u32>(params, 11),
                        read_arg::<u32>(params, 12),
                        read_arg::<u32>(params, 13),
                        read_arg::<u64>(params, 14),
                        read_arg::<u64>(params, 15),
                        read_arg::<i32>(params, 16),
                        read_arg::<i32>(params, 17),
                        read_arg::<i32>(params, 18),
                    )
                })
                else {
                    return;
                };
                if let (Some(x), Some(w), Some(abs)) =
                    (clone_vram(x_ptr), clone_vram(w_ptr), clone_vram(abs_ptr))
                {
                    let dq = if has_dq != 0 {
                        clone_vram(dq_ptr)
                    } else {
                        None
                    };
                    let b = if has_bias != 0 {
                        clone_vram(b_ptr)
                    } else {
                        None
                    };
                    let out_elems = (m as usize).saturating_mul(out_f as usize);
                    let mut out = vec![
                        0u8;
                        out_elems
                            .saturating_mul(mock_math::elem_bytes_for_float_code(dt))
                    ];
                    mock_math::eval_nf4_linear(
                        &x,
                        &w,
                        &abs,
                        dq.as_deref(),
                        b.as_deref(),
                        &mut out,
                        x_off as usize,
                        w_off as usize,
                        abs_off as usize,
                        dq_off as usize,
                        b_off as usize,
                        m as usize,
                        out_f as usize,
                        in_f as usize,
                        blk as usize,
                        dq_blk as usize,
                        false,
                        dt,
                    );
                    write_vram(out_ptr, &out);
                }
            }
            "fire_cuda_fake_quantize_per_tensor" => {
                // SAFETY: `fire_cuda_fake_quantize_per_tensor` passes 11 typed args.
                let (
                    Some(x_ptr),
                    Some(out_ptr),
                    Some(mask_ptr),
                    Some(x_off),
                    Some(n),
                    Some(scale),
                    Some(zp),
                    Some(qmin),
                    Some(qmax),
                    Some(write_mask),
                    Some(dt),
                ) = (unsafe {
                    (
                        read_arg::<u64>(params, 0),
                        read_arg::<u64>(params, 1),
                        read_arg::<u64>(params, 2),
                        read_arg::<u64>(params, 3),
                        read_arg::<u64>(params, 4),
                        read_arg::<f32>(params, 5),
                        read_arg::<i32>(params, 6),
                        read_arg::<i32>(params, 7),
                        read_arg::<i32>(params, 8),
                        read_arg::<i32>(params, 9),
                        read_arg::<i32>(params, 10),
                    )
                })
                else {
                    return;
                };
                if let Some(x) = clone_vram(x_ptr) {
                    let n_u = n as usize;
                    let mut out =
                        vec![0u8; n_u.saturating_mul(mock_math::elem_bytes_for_float_code(dt))];
                    let mut mb = (write_mask != 0).then(|| vec![0u8; n_u]);
                    mock_math::eval_fake_quantize_per_tensor(
                        &x,
                        &mut out,
                        mb.as_deref_mut(),
                        x_off as usize,
                        n_u,
                        scale,
                        zp,
                        qmin,
                        qmax,
                        dt,
                    );
                    write_vram(out_ptr, &out);
                    if let Some(m_bytes) = mb.as_deref() {
                        write_vram(mask_ptr, m_bytes);
                    }
                }
            }
            "fire_cuda_cdist_fwd" => {
                // SAFETY: `fire_cuda_cdist_fwd` passes 11 typed args.
                let (
                    Some(x1_ptr),
                    Some(x2_ptr),
                    Some(out_ptr),
                    Some(x1_off),
                    Some(x2_off),
                    Some(batch),
                    Some(n1),
                    Some(n2),
                    Some(d),
                    Some(p),
                    Some(dt),
                ) = (unsafe {
                    (
                        read_arg::<u64>(params, 0),
                        read_arg::<u64>(params, 1),
                        read_arg::<u64>(params, 2),
                        read_arg::<u64>(params, 3),
                        read_arg::<u64>(params, 4),
                        read_arg::<u32>(params, 5),
                        read_arg::<u32>(params, 6),
                        read_arg::<u32>(params, 7),
                        read_arg::<u32>(params, 8),
                        read_arg::<f32>(params, 9),
                        read_arg::<i32>(params, 10),
                    )
                })
                else {
                    return;
                };
                let x1 = clone_vram(x1_ptr).unwrap_or_default();
                let x2 = clone_vram(x2_ptr).unwrap_or_default();
                let out_elems = (batch as usize)
                    .saturating_mul(n1 as usize)
                    .saturating_mul(n2 as usize);
                let mut out =
                    vec![0u8; out_elems.saturating_mul(mock_math::elem_bytes_for_float_code(dt))];
                mock_math::eval_cdist(
                    &x1,
                    &x2,
                    &mut out,
                    x1_off as usize,
                    x2_off as usize,
                    batch as usize,
                    n1 as usize,
                    n2 as usize,
                    d as usize,
                    p,
                    dt,
                );
                write_vram(out_ptr, &out);
            }
            "fire_cuda_special_unary" => {
                // SAFETY: `fire_cuda_special_unary` passes 7 typed args.
                let (
                    Some(x_ptr),
                    Some(out_ptr),
                    Some(x_off),
                    Some(n),
                    Some(op),
                    Some(param),
                    Some(dt),
                ) = (unsafe {
                    (
                        read_arg::<u64>(params, 0),
                        read_arg::<u64>(params, 1),
                        read_arg::<u64>(params, 2),
                        read_arg::<u64>(params, 3),
                        read_arg::<u32>(params, 4),
                        read_arg::<f32>(params, 5),
                        read_arg::<i32>(params, 6),
                    )
                })
                else {
                    return;
                };
                if let Some(x) = clone_vram(x_ptr) {
                    let n_u = n as usize;
                    let mut out =
                        vec![0u8; n_u.saturating_mul(mock_math::elem_bytes_for_float_code(dt))];
                    mock_math::eval_cuda_special_unary(
                        &x,
                        &mut out,
                        x_off as usize,
                        n_u,
                        op,
                        param,
                        dt,
                    );
                    write_vram(out_ptr, &out);
                }
            }
            "fire_cuda_special_binary" => {
                // SAFETY: `fire_cuda_special_binary` passes 8 typed args.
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
                        read_arg::<u64>(params, 0),
                        read_arg::<u64>(params, 1),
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
                if let (Some(a), Some(b)) = (clone_vram(a_ptr), clone_vram(b_ptr)) {
                    let n_u = n as usize;
                    let mut out =
                        vec![0u8; n_u.saturating_mul(mock_math::elem_bytes_for_float_code(dt))];
                    mock_math::eval_cuda_special_binary(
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
            "fire_cuda_bitwise_int" => {
                // SAFETY: `fire_cuda_bitwise_int` passes 8 typed args.
                let (
                    Some(a_ptr),
                    Some(b_ptr),
                    Some(out_ptr),
                    Some(a_off),
                    Some(b_off),
                    Some(n),
                    Some(op),
                    Some(idt),
                ) = (unsafe {
                    (
                        read_arg::<u64>(params, 0),
                        read_arg::<u64>(params, 1),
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
                if let Some(a) = clone_vram(a_ptr) {
                    let b = clone_vram(b_ptr);
                    let n_u = n as usize;
                    let elem_sz = match idt {
                        0 => 4,
                        1 => 8,
                        _ => 1,
                    };
                    let mut out = vec![0u8; n_u.saturating_mul(elem_sz)];
                    mock_math::eval_bitwise_int(
                        &a,
                        b.as_deref(),
                        &mut out,
                        a_off as usize,
                        b_off as usize,
                        n_u,
                        op,
                        idt,
                    );
                    write_vram(out_ptr, &out);
                }
            }
            "fire_cuda_searchsorted" => {
                // SAFETY: `fire_cuda_searchsorted` passes 11 typed args.
                let (
                    Some(s_ptr),
                    Some(v_ptr),
                    Some(out_ptr),
                    Some(s_off),
                    Some(v_off),
                    Some(num_rows),
                    Some(sorted_rows),
                    Some(sorted_len),
                    Some(vpr),
                    Some(right),
                    Some(dt),
                ) = (unsafe {
                    (
                        read_arg::<u64>(params, 0),
                        read_arg::<u64>(params, 1),
                        read_arg::<u64>(params, 2),
                        read_arg::<u64>(params, 3),
                        read_arg::<u64>(params, 4),
                        read_arg::<u64>(params, 5),
                        read_arg::<u64>(params, 6),
                        read_arg::<u64>(params, 7),
                        read_arg::<u64>(params, 8),
                        read_arg::<i32>(params, 9),
                        read_arg::<i32>(params, 10),
                    )
                })
                else {
                    return;
                };
                let s = clone_vram(s_ptr).unwrap_or_default();
                if let Some(v) = clone_vram(v_ptr) {
                    let total = (num_rows as usize).saturating_mul(vpr as usize);
                    let mut out = vec![0u8; total.saturating_mul(4)];
                    mock_math::eval_searchsorted(
                        &s,
                        &v,
                        &mut out,
                        s_off as usize,
                        v_off as usize,
                        num_rows as usize,
                        sorted_rows as usize,
                        sorted_len as usize,
                        vpr as usize,
                        right != 0,
                        dt,
                    );
                    write_vram(out_ptr, &out);
                }
            }
            "fire_cuda_masked_reduce" => {
                // SAFETY: `fire_cuda_masked_reduce` passes 10 typed args.
                let (
                    Some(x_ptr),
                    Some(m_ptr),
                    Some(out_ptr),
                    Some(x_off),
                    Some(m_off),
                    Some(outer),
                    Some(axis),
                    Some(inner),
                    Some(op),
                    Some(dt),
                ) = (unsafe {
                    (
                        read_arg::<u64>(params, 0),
                        read_arg::<u64>(params, 1),
                        read_arg::<u64>(params, 2),
                        read_arg::<u64>(params, 3),
                        read_arg::<u64>(params, 4),
                        read_arg::<u64>(params, 5),
                        read_arg::<u64>(params, 6),
                        read_arg::<u64>(params, 7),
                        read_arg::<u32>(params, 8),
                        read_arg::<i32>(params, 9),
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
                    x_off as usize,
                    m_off as usize,
                    outer as usize,
                    axis as usize,
                    inner as usize,
                    op,
                    false,
                    dt,
                );
                write_vram(out_ptr, &out);
            }
            "cast_17dtype_kernel" => {
                // SAFETY: `cast_17dtype_kernel` passes 9 typed args.
                let (
                    Some(src_ptr),
                    Some(dst_ptr),
                    Some(meta_ptr),
                    Some(src_off),
                    Some(n),
                    Some(rank),
                    Some(is_contig),
                    Some(src_dt),
                    Some(dst_dt),
                ) = (unsafe {
                    (
                        read_arg::<u64>(params, 0),
                        read_arg::<u64>(params, 1),
                        read_arg::<u64>(params, 2),
                        read_arg::<u64>(params, 3),
                        read_arg::<u64>(params, 4),
                        read_arg::<u32>(params, 5),
                        read_arg::<i32>(params, 6),
                        read_arg::<i32>(params, 7),
                        read_arg::<i32>(params, 8),
                    )
                })
                else {
                    return;
                };
                if let Some(src) = clone_vram(src_ptr) {
                    let meta = if is_contig == 0 && meta_ptr != 0 {
                        clone_vram(meta_ptr)
                    } else {
                        None
                    };
                    let n_u = n as usize;
                    let mut out =
                        vec![0u8; n_u.saturating_mul(mock_math::dtype17_elem_bytes(dst_dt))];
                    mock_math::eval_cast_dtype17(
                        &src,
                        &mut out,
                        meta.as_deref(),
                        src_off as usize,
                        n_u,
                        rank as usize,
                        is_contig != 0,
                        src_dt,
                        dst_dt,
                    );
                    write_vram(dst_ptr, &out);
                }
            }
            "contiguous_copy_17dtype_kernel" => {
                // SAFETY: `contiguous_copy_17dtype_kernel` passes 7 typed args.
                let (
                    Some(src_ptr),
                    Some(dst_ptr),
                    Some(meta_ptr),
                    Some(src_off),
                    Some(n),
                    Some(rank),
                    Some(elem_bytes),
                ) = (unsafe {
                    (
                        read_arg::<u64>(params, 0),
                        read_arg::<u64>(params, 1),
                        read_arg::<u64>(params, 2),
                        read_arg::<u64>(params, 3),
                        read_arg::<u64>(params, 4),
                        read_arg::<u32>(params, 5),
                        read_arg::<u32>(params, 6),
                    )
                })
                else {
                    return;
                };
                if let Some(src) = clone_vram(src_ptr) {
                    let meta = if meta_ptr != 0 {
                        clone_vram(meta_ptr)
                    } else {
                        None
                    };
                    let n_u = n as usize;
                    let eb = elem_bytes as usize;
                    let mut out = vec![0u8; n_u.saturating_mul(eb)];
                    mock_math::eval_contiguous_copy17(
                        &src,
                        &mut out,
                        meta.as_deref(),
                        src_off as usize,
                        n_u,
                        rank as usize,
                        eb,
                    );
                    write_vram(dst_ptr, &out);
                }
            }
            "int17_unary_kernel" => {
                // SAFETY: `int17_unary_kernel` passes 6 typed args.
                let (Some(x_ptr), Some(out_ptr), Some(x_off), Some(n), Some(op), Some(dt17)) = (unsafe {
                    (
                        read_arg::<u64>(params, 0),
                        read_arg::<u64>(params, 1),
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
                        vec![0u8; n_u.saturating_mul(mock_math::dtype17_elem_bytes(dt17))];
                    mock_math::eval_int17_unary(&x, &mut out, x_off as usize, n_u, op, dt17);
                    write_vram(out_ptr, &out);
                }
            }
            "int17_binary_kernel" => {
                // SAFETY: `int17_binary_kernel` passes 8 typed args.
                let (
                    Some(a_ptr),
                    Some(b_ptr),
                    Some(out_ptr),
                    Some(a_off),
                    Some(b_off),
                    Some(n),
                    Some(op),
                    Some(dt17),
                ) = (unsafe {
                    (
                        read_arg::<u64>(params, 0),
                        read_arg::<u64>(params, 1),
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
                if let (Some(a), Some(b)) = (clone_vram(a_ptr), clone_vram(b_ptr)) {
                    let n_u = n as usize;
                    let mut out =
                        vec![0u8; n_u.saturating_mul(mock_math::dtype17_elem_bytes(dt17))];
                    mock_math::eval_int17_binary(
                        &a,
                        &b,
                        &mut out,
                        a_off as usize,
                        b_off as usize,
                        n_u,
                        op,
                        dt17,
                    );
                    write_vram(out_ptr, &out);
                }
            }
            "int17_bitwise_kernel" => {
                // SAFETY: `int17_bitwise_kernel` passes 8 typed args.
                let (
                    Some(a_ptr),
                    Some(b_ptr),
                    Some(out_ptr),
                    Some(a_off),
                    Some(b_off),
                    Some(n),
                    Some(op),
                    Some(dt17),
                ) = (unsafe {
                    (
                        read_arg::<u64>(params, 0),
                        read_arg::<u64>(params, 1),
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
                if let Some(a) = clone_vram(a_ptr) {
                    let b = if b_ptr != 0 { clone_vram(b_ptr) } else { None };
                    let n_u = n as usize;
                    let mut out =
                        vec![0u8; n_u.saturating_mul(mock_math::dtype17_elem_bytes(dt17))];
                    mock_math::eval_int17_bitwise(
                        &a,
                        b.as_deref(),
                        &mut out,
                        a_off as usize,
                        b_off as usize,
                        n_u,
                        op,
                        dt17,
                    );
                    write_vram(out_ptr, &out);
                }
            }
            "int17_compare_kernel" => {
                // SAFETY: `int17_compare_kernel` passes 8 typed args.
                let (
                    Some(a_ptr),
                    Some(b_ptr),
                    Some(out_ptr),
                    Some(a_off),
                    Some(b_off),
                    Some(n),
                    Some(cmp_code),
                    Some(dt17),
                ) = (unsafe {
                    (
                        read_arg::<u64>(params, 0),
                        read_arg::<u64>(params, 1),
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
                if let (Some(a), Some(b)) = (clone_vram(a_ptr), clone_vram(b_ptr)) {
                    let n_u = n as usize;
                    let mut out = vec![0u8; n_u];
                    mock_math::eval_int17_compare(
                        &a,
                        &b,
                        &mut out,
                        a_off as usize,
                        b_off as usize,
                        n_u,
                        cmp_code,
                        dt17,
                    );
                    write_vram(out_ptr, &out);
                }
            }
            "int17_reduce_kernel" => {
                // SAFETY: `int17_reduce_kernel` passes 9 typed args.
                let (
                    Some(x_ptr),
                    Some(out_ptr),
                    Some(x_off),
                    Some(outer),
                    Some(axis),
                    Some(inner),
                    Some(op_code),
                    Some(in_dt17),
                    Some(out_dt17),
                ) = (unsafe {
                    (
                        read_arg::<u64>(params, 0),
                        read_arg::<u64>(params, 1),
                        read_arg::<u64>(params, 2),
                        read_arg::<u64>(params, 3),
                        read_arg::<u64>(params, 4),
                        read_arg::<u64>(params, 5),
                        read_arg::<u32>(params, 6),
                        read_arg::<i32>(params, 7),
                        read_arg::<i32>(params, 8),
                    )
                })
                else {
                    return;
                };
                let x = clone_vram(x_ptr).unwrap_or_default();
                let slices = (outer as usize).saturating_mul(inner as usize);
                let mut out =
                    vec![0u8; slices.saturating_mul(mock_math::dtype17_elem_bytes(out_dt17))];
                mock_math::eval_int17_reduce(
                    &x,
                    &mut out,
                    x_off as usize,
                    outer as usize,
                    axis as usize,
                    inner as usize,
                    op_code,
                    in_dt17,
                    out_dt17,
                );
                write_vram(out_ptr, &out);
            }
            "int17_pred_kernel" => {
                // SAFETY: `int17_pred_kernel` passes 11 typed args.
                let (
                    Some(x_ptr),
                    Some(y_ptr),
                    Some(out_ptr),
                    Some(x_off),
                    Some(y_off),
                    Some(n),
                    Some(op_code),
                    Some(p0),
                    Some(p1),
                    Some(p2),
                    Some(dt17),
                ) = (unsafe {
                    (
                        read_arg::<u64>(params, 0),
                        read_arg::<u64>(params, 1),
                        read_arg::<u64>(params, 2),
                        read_arg::<u64>(params, 3),
                        read_arg::<u64>(params, 4),
                        read_arg::<u64>(params, 5),
                        read_arg::<u32>(params, 6),
                        read_arg::<f64>(params, 7),
                        read_arg::<f64>(params, 8),
                        read_arg::<f64>(params, 9),
                        read_arg::<i32>(params, 10),
                    )
                })
                else {
                    return;
                };
                if let Some(x) = clone_vram(x_ptr) {
                    let y = if y_ptr != 0 { clone_vram(y_ptr) } else { None };
                    let n_u = n as usize;
                    let elem_b = if op_code == 5 {
                        mock_math::dtype17_elem_bytes(dt17)
                    } else {
                        1
                    };
                    let mut out = vec![0u8; n_u.saturating_mul(elem_b)];
                    mock_math::eval_int17_pred(
                        &x,
                        y.as_deref(),
                        &mut out,
                        x_off as usize,
                        y_off as usize,
                        n_u,
                        op_code,
                        p0,
                        p1,
                        p2,
                        dt17,
                    );
                    write_vram(out_ptr, &out);
                }
            }
            "int17_where_kernel" => {
                // SAFETY: `int17_where_kernel` passes 9 typed args.
                let (
                    Some(c_ptr),
                    Some(a_ptr),
                    Some(b_ptr),
                    Some(out_ptr),
                    Some(c_off),
                    Some(a_off),
                    Some(b_off),
                    Some(n),
                    Some(elem_bytes),
                ) = (unsafe {
                    (
                        read_arg::<u64>(params, 0),
                        read_arg::<u64>(params, 1),
                        read_arg::<u64>(params, 2),
                        read_arg::<u64>(params, 3),
                        read_arg::<u64>(params, 4),
                        read_arg::<u64>(params, 5),
                        read_arg::<u64>(params, 6),
                        read_arg::<u64>(params, 7),
                        read_arg::<u32>(params, 8),
                    )
                })
                else {
                    return;
                };
                if let (Some(c), Some(a), Some(b)) =
                    (clone_vram(c_ptr), clone_vram(a_ptr), clone_vram(b_ptr))
                {
                    let n_u = n as usize;
                    let eb = elem_bytes as usize;
                    let mut out = vec![0u8; n_u.saturating_mul(eb)];
                    mock_math::eval_int17_where(
                        &c,
                        &a,
                        &b,
                        &mut out,
                        c_off as usize,
                        a_off as usize,
                        b_off as usize,
                        n_u,
                        eb,
                    );
                    write_vram(out_ptr, &out);
                }
            }
            "int17_gather_kernel" => {
                // SAFETY: `int17_gather_kernel` passes 12 typed args.
                let (
                    Some(x_ptr),
                    Some(idx_ptr),
                    Some(out_ptr),
                    Some(err_ptr),
                    Some(x_off),
                    Some(idx_off),
                    Some(outer),
                    Some(src_dim),
                    Some(idx_dim),
                    Some(inner),
                    Some(idx_is_i64),
                    Some(elem_bytes),
                ) = (unsafe {
                    (
                        read_arg::<u64>(params, 0),
                        read_arg::<u64>(params, 1),
                        read_arg::<u64>(params, 2),
                        read_arg::<u64>(params, 3),
                        read_arg::<u64>(params, 4),
                        read_arg::<u64>(params, 5),
                        read_arg::<u64>(params, 6),
                        read_arg::<u64>(params, 7),
                        read_arg::<u64>(params, 8),
                        read_arg::<u64>(params, 9),
                        read_arg::<i32>(params, 10),
                        read_arg::<u32>(params, 11),
                    )
                })
                else {
                    return;
                };
                if let (Some(x), Some(idx)) = (clone_vram(x_ptr), clone_vram(idx_ptr)) {
                    let total = (outer as usize)
                        .saturating_mul(idx_dim as usize)
                        .saturating_mul(inner as usize);
                    let eb = elem_bytes as usize;
                    let mut out = vec![0u8; total.saturating_mul(eb)];
                    let oob = mock_math::eval_int17_gather(
                        &x,
                        &idx,
                        &mut out,
                        x_off as usize,
                        idx_off as usize,
                        outer as usize,
                        src_dim as usize,
                        idx_dim as usize,
                        inner as usize,
                        idx_is_i64 != 0,
                        eb,
                    );
                    write_vram(out_ptr, &out);
                    if oob && err_ptr != 0 {
                        write_vram(err_ptr, &1u32.to_le_bytes());
                    }
                }
            }
            "int17_index_select_kernel" => {
                // SAFETY: `int17_index_select_kernel` passes 12 typed args.
                let (
                    Some(x_ptr),
                    Some(idx_ptr),
                    Some(out_ptr),
                    Some(err_ptr),
                    Some(x_off),
                    Some(idx_off),
                    Some(outer),
                    Some(src_dim),
                    Some(idx_len),
                    Some(inner),
                    Some(idx_is_i64),
                    Some(elem_bytes),
                ) = (unsafe {
                    (
                        read_arg::<u64>(params, 0),
                        read_arg::<u64>(params, 1),
                        read_arg::<u64>(params, 2),
                        read_arg::<u64>(params, 3),
                        read_arg::<u64>(params, 4),
                        read_arg::<u64>(params, 5),
                        read_arg::<u64>(params, 6),
                        read_arg::<u64>(params, 7),
                        read_arg::<u64>(params, 8),
                        read_arg::<u64>(params, 9),
                        read_arg::<i32>(params, 10),
                        read_arg::<u32>(params, 11),
                    )
                })
                else {
                    return;
                };
                if let (Some(x), Some(idx)) = (clone_vram(x_ptr), clone_vram(idx_ptr)) {
                    let total = (outer as usize)
                        .saturating_mul(idx_len as usize)
                        .saturating_mul(inner as usize);
                    let eb = elem_bytes as usize;
                    let mut out = vec![0u8; total.saturating_mul(eb)];
                    let oob = mock_math::eval_int17_index_select(
                        &x,
                        &idx,
                        &mut out,
                        x_off as usize,
                        idx_off as usize,
                        outer as usize,
                        src_dim as usize,
                        idx_len as usize,
                        inner as usize,
                        idx_is_i64 != 0,
                        eb,
                    );
                    write_vram(out_ptr, &out);
                    if oob && err_ptr != 0 {
                        write_vram(err_ptr, &1u32.to_le_bytes());
                    }
                }
            }
            _ => {
                // SAFETY: `params` is a valid CUDA launch parameter array for the kernel named
                // by `kernel_name`, and `clone_vram`/`write_vram` access the mock VRAM map safely.
                let handled = unsafe {
                    crate::cuda::ops_dispatch_nanochat::try_eval_mock_nanochat_kernel(
                        kernel_name,
                        params,
                        clone_vram,
                        write_vram,
                    )
                };
                if !handled {
                    // SAFETY: Same contract for Wave 2 (`P2`) CUDA kernels.
                    let _ = unsafe {
                        crate::cuda::ops_dispatch_p2::try_eval_mock_p2_kernel(
                            kernel_name,
                            params,
                            clone_vram,
                            write_vram,
                        )
                    };
                }
            }
        }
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
        LAUNCH_COUNT.fetch_add(1, Ordering::Relaxed);
        let kname = func_table()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&(f as usize))
            .cloned();
        if let Some(name) = kname {
            // SAFETY: `kernel_params` adheres to `name`'s ABI as marshaled by `CudaContext::launch_*`.
            unsafe { simulate_cuda_kernel(&name, kernel_params) };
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

    fn read_vram_at(ptr: CuDevicePtr) -> Option<Vec<u8>> {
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

    fn write_vram_at(ptr: CuDevicePtr, data: &[u8]) -> bool {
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
        LAUNCH_COUNT.fetch_add(1, Ordering::Relaxed);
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda::driver::{CuFunction, CuResult, CuStream, LoadedCudaDriver};
    use crate::cuda::nvrtc::{
        NvrtcCompiler, NvrtcProgram, NvrtcResult, NvrtcSymbols, NVRTC_SUCCESS,
    };
    use crate::cuda::pool::mock_vram::mock_runtime_symbols;
    use std::ffi::{c_char, c_int, c_uint};
    use std::ptr;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Debug, Clone, PartialEq, Eq)]
    struct RecordedLaunch {
        grid: [u32; 3],
        block: [u32; 3],
        shared_mem: u32,
        first_arg_u64: u64,
        second_arg_u64: u64,
    }

    static TEST_SERIAL: Mutex<()> = Mutex::new(());
    static LAUNCH_LOG: OnceLock<Mutex<Vec<RecordedLaunch>>> = OnceLock::new();
    static SYNC_COUNTER: AtomicUsize = AtomicUsize::new(0);
    static COMPILE_COUNTER: AtomicUsize = AtomicUsize::new(0);

    fn launch_log() -> &'static Mutex<Vec<RecordedLaunch>> {
        LAUNCH_LOG.get_or_init(|| Mutex::new(Vec::new()))
    }

    unsafe extern "system" fn recording_launch(
        f: CuFunction,
        gx: c_uint,
        gy: c_uint,
        gz: c_uint,
        bx: c_uint,
        by: c_uint,
        bz: c_uint,
        sm: c_uint,
        st: CuStream,
        params: *mut *mut c_void,
        extra: *mut *mut c_void,
    ) -> CuResult {
        if f.is_null() || gx == 0 || gy == 0 || gz == 0 || bx == 0 || by == 0 || bz == 0 {
            return 1;
        }
        let (first, second) = if params.is_null() {
            (0u64, 0u64)
        } else {
            // SAFETY: Every launcher passes at least 2 valid leading `u64` device pointer slots.
            unsafe {
                let p0 = *params;
                let p1 = *params.add(1);
                let v0 = if p0.is_null() { 0 } else { *(p0.cast::<u64>()) };
                let v1 = if p1.is_null() { 0 } else { *(p1.cast::<u64>()) };
                (v0, v1)
            }
        };
        launch_log()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(RecordedLaunch {
                grid: [gx, gy, gz],
                block: [bx, by, bz],
                shared_mem: sm,
                first_arg_u64: first,
                second_arg_u64: second,
            });
        // SAFETY: Forwarding to baseline mock driver launch symbol.
        unsafe {
            (mock_runtime_symbols().cu_launch_kernel)(
                f, gx, gy, gz, bx, by, bz, sm, st, params, extra,
            )
        }
    }

    unsafe extern "system" fn recording_sync(st: CuStream) -> CuResult {
        SYNC_COUNTER.fetch_add(1, Ordering::Relaxed);
        // SAFETY: Forwarding to baseline mock driver sync symbol.
        unsafe { (mock_runtime_symbols().cu_stream_synchronize)(st) }
    }

    unsafe extern "C" fn mock_nvrtc_create(
        prog: *mut NvrtcProgram,
        _src: *const c_char,
        _name: *const c_char,
        _nh: c_int,
        _h: *const *const c_char,
        _inc: *const *const c_char,
    ) -> NvrtcResult {
        // SAFETY: Caller passes valid output handle pointer.
        unsafe { *prog = 0x55usize as NvrtcProgram };
        NVRTC_SUCCESS
    }

    unsafe extern "C" fn mock_nvrtc_compile(
        _prog: NvrtcProgram,
        _n: c_int,
        _opts: *const *const c_char,
    ) -> NvrtcResult {
        COMPILE_COUNTER.fetch_add(1, Ordering::Relaxed);
        NVRTC_SUCCESS
    }

    unsafe extern "C" fn mock_nvrtc_ptx_size(_prog: NvrtcProgram, sz: *mut usize) -> NvrtcResult {
        // SAFETY: Caller passes valid output pointer.
        unsafe { *sz = 12 };
        NVRTC_SUCCESS
    }

    unsafe extern "C" fn mock_nvrtc_ptx(_prog: NvrtcProgram, buf: *mut c_char) -> NvrtcResult {
        let ptx = b".version 8\n\0";
        // SAFETY: Caller allocated 12 bytes matching `mock_nvrtc_ptx_size`.
        unsafe {
            ptr::copy_nonoverlapping(ptx.as_ptr(), buf.cast::<u8>(), ptx.len());
        }
        NVRTC_SUCCESS
    }

    unsafe extern "C" fn mock_nvrtc_log_size(_prog: NvrtcProgram, sz: *mut usize) -> NvrtcResult {
        // SAFETY: Caller passes valid output pointer.
        unsafe { *sz = 0 };
        NVRTC_SUCCESS
    }

    unsafe extern "C" fn mock_nvrtc_log(_prog: NvrtcProgram, _buf: *mut c_char) -> NvrtcResult {
        NVRTC_SUCCESS
    }

    unsafe extern "C" fn mock_nvrtc_destroy(prog: *mut NvrtcProgram) -> NvrtcResult {
        // SAFETY: Caller passes valid pointer.
        unsafe { *prog = ptr::null_mut() };
        NVRTC_SUCCESS
    }

    fn make_mock_nvrtc() -> NvrtcCompiler {
        NvrtcCompiler::from_symbols(NvrtcSymbols {
            nvrtc_create_program: mock_nvrtc_create,
            nvrtc_compile_program: mock_nvrtc_compile,
            nvrtc_get_ptx_size: mock_nvrtc_ptx_size,
            nvrtc_get_ptx: mock_nvrtc_ptx,
            nvrtc_get_program_log_size: mock_nvrtc_log_size,
            nvrtc_get_program_log: mock_nvrtc_log,
            nvrtc_destroy_program: mock_nvrtc_destroy,
        })
    }

    fn make_mock_driver() -> Arc<LoadedCudaDriver> {
        let mut syms = mock_runtime_symbols();
        syms.cu_launch_kernel = recording_launch;
        syms.cu_stream_synchronize = recording_sync;
        Arc::new(LoadedCudaDriver::from_symbols(syms))
    }

    fn temp_cache_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "fire_cuda_ops_dispatch_{tag}_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn ops_dispatch_launches_all_core_and_wave10_kernels_with_2tier_ptx_cache_and_sync() {
        let _guard = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        launch_log()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        SYNC_COUNTER.store(0, Ordering::Relaxed);
        COMPILE_COUNTER.store(0, Ordering::Relaxed);

        let cache_dir = temp_cache_dir("all_launchers");
        let drv = make_mock_driver();
        let ctx = CudaContext::from_parts(
            0,
            Arc::clone(&drv),
            Some(make_mock_nvrtc()),
            None,
            Some(cache_dir.clone()),
        )
        .expect("init mock CudaContext");

        let x = ctx.alloc_zeroed(1024).expect("x");
        let y = ctx.alloc_zeroed(1024).expect("y");
        let mut out = ctx.alloc_zeroed(1024).expect("out");
        let mut out_i32 = ctx.alloc_zeroed(1024).expect("out_i32");
        let mut mean_buf = ctx.alloc_zeroed(256).expect("mean");
        let mut rstd_buf = ctx.alloc_zeroed(256).expect("rstd");
        let mut mask_u8 = ctx.alloc_zeroed(256).expect("mask_u8");
        let scales = ctx.alloc_zeroed(256).expect("scales");
        let zeros = ctx.alloc_zeroed(256).expect("zeros");
        let bias = ctx.alloc_zeroed(256).expect("bias");
        let w_packed = ctx.alloc_zeroed(256).expect("w_packed");
        let dq_scales = ctx.alloc_zeroed(256).expect("dq_scales");

        // 1. launch_unary (cold -> memory hit)
        let t1 = ctx
            .launch_unary(&x, &mut out, 0, 64, UnaryOp::Silu, DType::F32)
            .expect("unary cold");
        assert_eq!(t1, PtxCacheHit::Compiled);
        let t2 = ctx
            .launch_unary(&x, &mut out, 0, 64, UnaryOp::Silu, DType::F32)
            .expect("unary warm");
        assert_eq!(t2, PtxCacheHit::Memory);

        // Verify marshaled leading device pointers & grid/block dims.
        {
            let log = launch_log().lock().unwrap_or_else(|e| e.into_inner());
            let rec = log.last().expect("recorded launch");
            assert_eq!(rec.grid, [1, 1, 1]);
            assert_eq!(rec.block, [256, 1, 1]);
            assert_eq!(rec.first_arg_u64, x.device_ptr());
            assert_eq!(rec.second_arg_u64, out.device_ptr());
        }

        // 2. launch_binary_dense
        assert_eq!(
            ctx.launch_binary_dense(&x, &y, &mut out, 0, 0, 128, BinaryOp::Add, DType::F16)
                .expect("binary_dense"),
            PtxCacheHit::Compiled
        );

        // 3. launch_matmul_tiled
        assert_eq!(
            ctx.launch_matmul_tiled(&x, &y, &mut out, 0, 0, 2, 4, 8, 6, DType::BF16)
                .expect("matmul_tiled"),
            PtxCacheHit::Compiled
        );

        // 4. launch_softmax
        assert_eq!(
            ctx.launch_softmax(&x, &mut out, 0, 4, 8, 2, true, DType::F32)
                .expect("softmax"),
            PtxCacheHit::Compiled
        );

        // 5. launch_rms_norm
        assert_eq!(
            ctx.launch_rms_norm(&x, Some(&y), &mut out, 0, 0, 4, 16, 1e-5, DType::F32)
                .expect("rms_norm"),
            PtxCacheHit::Compiled
        );

        // 6. launch_layer_norm
        assert_eq!(
            ctx.launch_layer_norm(
                &x,
                Some(&y),
                Some(&bias),
                &mut out,
                Some(&mut mean_buf),
                Some(&mut rstd_buf),
                0,
                0,
                0,
                4,
                16,
                1e-5,
                DType::F32,
            )
            .expect("layer_norm"),
            PtxCacheHit::Compiled
        );

        // 7. launch_reduce_axis
        assert_eq!(
            ctx.launch_reduce_axis(&x, &mut out, 0, 4, 8, 2, CudaReduceOp::Var, DType::F32)
                .expect("reduce_axis"),
            PtxCacheHit::Compiled
        );

        // 8. launch_int4_linear
        assert_eq!(
            ctx.launch_int4_linear(
                &x,
                &w_packed,
                &scales,
                Some(&zeros),
                Some(&bias),
                &mut out,
                0,
                0,
                0,
                0,
                0,
                4,
                8,
                16,
                8,
                DType::F32,
            )
            .expect("int4_linear"),
            PtxCacheHit::Compiled
        );

        // 9. launch_nf4_linear (with double quantization)
        assert_eq!(
            ctx.launch_nf4_linear(
                &x,
                &w_packed,
                &zeros,
                Some(&dq_scales),
                Some(&bias),
                &mut out,
                0,
                0,
                0,
                0,
                0,
                4,
                8,
                16,
                8,
                4,
                DType::F32,
            )
            .expect("nf4_linear"),
            PtxCacheHit::Compiled
        );

        // 10. launch_fake_quantize_per_tensor
        assert_eq!(
            ctx.launch_fake_quantize_per_tensor(
                &x,
                &mut out,
                Some(&mut mask_u8),
                0,
                64,
                0.05,
                0,
                -128,
                127,
                DType::F32,
            )
            .expect("fake_quantize"),
            PtxCacheHit::Compiled
        );

        // 11. launch_cdist
        assert_eq!(
            ctx.launch_cdist(&x, &y, &mut out, 0, 0, 2, 4, 5, 8, 2.0, DType::F32)
                .expect("cdist"),
            PtxCacheHit::Compiled
        );
        {
            let log = launch_log().lock().unwrap_or_else(|e| e.into_inner());
            let rec = log.last().expect("recorded cdist launch");
            assert_eq!(rec.grid, [1, 1, 2]);
            assert_eq!(rec.block, [16, 16, 1]);
            assert_eq!(rec.first_arg_u64, x.device_ptr());
            assert_eq!(rec.second_arg_u64, y.device_ptr());
        }

        // 12. launch_special_unary
        assert_eq!(
            ctx.launch_special_unary(
                &x,
                &mut out,
                0,
                64,
                CudaSpecialUnaryOp::Digamma,
                0.0,
                DType::F32,
            )
            .expect("special_unary"),
            PtxCacheHit::Compiled
        );

        // 13. launch_special_binary
        assert_eq!(
            ctx.launch_special_binary(
                &x,
                &y,
                &mut out,
                0,
                0,
                64,
                CudaSpecialBinaryOp::LogAddExp,
                DType::F32,
            )
            .expect("special_binary"),
            PtxCacheHit::Compiled
        );

        // 14. launch_bitwise_int (binary And + unary Not with None rhs)
        assert_eq!(
            ctx.launch_bitwise_int(
                &x,
                Some(&y),
                &mut out,
                0,
                0,
                64,
                CudaBitwiseOp::And,
                DType::I32
            )
            .expect("bitwise_and"),
            PtxCacheHit::Compiled
        );
        assert_eq!(
            ctx.launch_bitwise_int(&x, None, &mut out, 0, 0, 64, CudaBitwiseOp::Not, DType::I32)
                .expect("bitwise_not"),
            PtxCacheHit::Memory
        );

        // 15. launch_searchsorted
        assert_eq!(
            ctx.launch_searchsorted(&x, &y, &mut out_i32, 0, 0, 4, 1, 16, 8, true, DType::F32)
                .expect("searchsorted"),
            PtxCacheHit::Compiled
        );

        // 16. launch_masked_reduce
        assert_eq!(
            ctx.launch_masked_reduce(
                &x,
                &mask_u8,
                &mut out,
                0,
                0,
                4,
                8,
                2,
                CudaMaskedReduceOp::Mean,
                DType::F32,
            )
            .expect("masked_reduce"),
            PtxCacheHit::Compiled
        );

        let launches_after_ctx1 = launch_log().lock().unwrap_or_else(|e| e.into_inner()).len();
        assert_eq!(launches_after_ctx1, 18);
        let sync_before = SYNC_COUNTER.load(Ordering::Relaxed);
        assert!(
            sync_before < 18,
            "default-stream async launches must not force per-launch cuStreamSynchronize (got {sync_before})"
        );
        ctx.synchronize().expect("explicit synchronize");
        assert_eq!(SYNC_COUNTER.load(Ordering::Relaxed), sync_before + 1);
        assert_eq!(COMPILE_COUNTER.load(Ordering::Relaxed), 16);

        // Verify Disk tier PTX cache hit on a brand-new CudaContext sharing the same cache_dir!
        let ctx2 = CudaContext::from_parts(
            0,
            drv,
            Some(make_mock_nvrtc()),
            None,
            Some(cache_dir.clone()),
        )
        .expect("init second mock CudaContext");
        let x2 = ctx2.alloc_zeroed(256).expect("x2");
        let mut out2 = ctx2.alloc_zeroed(256).expect("out2");
        let disk_hit = ctx2
            .launch_unary(&x2, &mut out2, 0, 32, UnaryOp::Exp, DType::F32)
            .expect("unary disk hit");
        assert_eq!(disk_hit, PtxCacheHit::Disk);
        assert_eq!(
            COMPILE_COUNTER.load(Ordering::Relaxed),
            16,
            "disk PTX cache hit must not invoke NVRTC"
        );

        let _ = std::fs::remove_dir_all(&cache_dir);
    }

    #[test]
    fn ops_dispatch_rejects_foreign_pool_bad_shapes_bad_dtypes_and_handles_transfers() {
        let _guard = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        launch_log()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();

        let drv = make_mock_driver();
        let ctx_a =
            CudaContext::from_parts(0, Arc::clone(&drv), Some(make_mock_nvrtc()), None, None)
                .expect("ctx_a");
        let ctx_b =
            CudaContext::from_parts(0, drv, Some(make_mock_nvrtc()), None, None).expect("ctx_b");

        let a = ctx_a
            .alloc_from_bytes(&[1, 2, 3, 4, 5, 6, 7, 8])
            .expect("a");
        let mut b = ctx_a.alloc_zeroed(8).expect("b");
        let mut foreign = ctx_b.alloc_zeroed(8).expect("foreign");

        // Host & D2D transfer helpers round-trip cleanly on mock_vram.
        assert_eq!(
            a.copy_to_host_bytes().expect("buf copy_to_host"),
            vec![1, 2, 3, 4, 5, 6, 7, 8]
        );
        ctx_a.copy_device_to_device(&a, &mut b).expect("d2d");
        assert_eq!(
            ctx_a.copy_to_host_bytes(&b).expect("ctx copy_to_host"),
            vec![1, 2, 3, 4, 5, 6, 7, 8]
        );
        ctx_a
            .write_from_host_bytes(&mut b, &[9, 8, 7, 6, 5, 4, 3, 2])
            .expect("ctx write_from_host");
        assert_eq!(
            b.copy_to_host_bytes().expect("d2h after write"),
            vec![9, 8, 7, 6, 5, 4, 3, 2]
        );

        // Cross-context/pool buffers on the SAME ordinal 0 must return DeviceMismatch!
        assert!(matches!(
            ctx_a.copy_device_to_device(&a, &mut foreign),
            Err(FireError::DeviceMismatch(_))
        ));
        assert!(matches!(
            ctx_a.copy_to_host_bytes(&foreign),
            Err(FireError::DeviceMismatch(_))
        ));
        assert!(matches!(
            ctx_a.write_from_host_bytes(&mut foreign, &[0; 8]),
            Err(FireError::DeviceMismatch(_))
        ));
        assert!(matches!(
            ctx_a.launch_unary(&a, &mut foreign, 0, 2, UnaryOp::Neg, DType::F32),
            Err(FireError::DeviceMismatch(_))
        ));
        assert!(matches!(
            ctx_a.launch_binary_dense(&a, &foreign, &mut b, 0, 0, 2, BinaryOp::Mul, DType::F32),
            Err(FireError::DeviceMismatch(_))
        ));
        assert!(matches!(
            ctx_a.launch_reduce_axis(&foreign, &mut b, 0, 1, 2, 1, CudaReduceOp::Sum, DType::F32),
            Err(FireError::DeviceMismatch(_))
        ));
        assert!(matches!(
            ctx_a.launch_special_unary(
                &foreign,
                &mut b,
                0,
                2,
                CudaSpecialUnaryOp::Erf,
                0.0,
                DType::F32
            ),
            Err(FireError::DeviceMismatch(_))
        ));
        assert!(matches!(
            ctx_a.launch_bitwise_int(
                &a,
                Some(&foreign),
                &mut b,
                0,
                0,
                2,
                CudaBitwiseOp::Xor,
                DType::I32
            ),
            Err(FireError::DeviceMismatch(_))
        ));
        assert!(matches!(
            ctx_a.launch_matmul_tiled(&a, &foreign, &mut b, 0, 0, 1, 1, 2, 1, DType::F32),
            Err(FireError::DeviceMismatch(_))
        ));
        assert!(matches!(
            ctx_a.launch_softmax(&foreign, &mut b, 0, 1, 2, 1, false, DType::F32),
            Err(FireError::DeviceMismatch(_))
        ));
        assert!(matches!(
            ctx_a.launch_rms_norm(&a, Some(&foreign), &mut b, 0, 0, 1, 2, 1e-5, DType::F32),
            Err(FireError::DeviceMismatch(_))
        ));
        assert!(matches!(
            ctx_a.launch_layer_norm(
                &a,
                None,
                Some(&foreign),
                &mut b,
                None,
                None,
                0,
                0,
                0,
                1,
                2,
                1e-5,
                DType::F32,
            ),
            Err(FireError::DeviceMismatch(_))
        ));
        assert!(matches!(
            ctx_a.launch_searchsorted(&foreign, &a, &mut b, 0, 0, 1, 1, 2, 2, false, DType::F32),
            Err(FireError::DeviceMismatch(_))
        ));
        assert!(matches!(
            ctx_a.launch_masked_reduce(
                &a,
                &foreign,
                &mut b,
                0,
                0,
                1,
                2,
                1,
                CudaMaskedReduceOp::Sum,
                DType::F32
            ),
            Err(FireError::DeviceMismatch(_))
        ));

        // DType & parameter validation errors.
        assert!(matches!(
            ctx_a.launch_layer_norm(
                &a,
                None,
                None,
                &mut b,
                Some(&mut ctx_a.alloc_zeroed(4).expect("mean")),
                None,
                0,
                0,
                0,
                1,
                2,
                1e-5,
                DType::F32,
            ),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            ctx_a.launch_int4_linear(
                &a,
                &a,
                &a,
                None,
                None,
                &mut b,
                0,
                0,
                0,
                0,
                0,
                1,
                1,
                5,
                4,
                DType::F32
            ),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            ctx_a.launch_nf4_linear(
                &a,
                &a,
                &a,
                Some(&a),
                None,
                &mut b,
                0,
                0,
                0,
                0,
                0,
                1,
                1,
                2,
                2,
                0,
                DType::F32
            ),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            ctx_a.launch_searchsorted(&a, &a, &mut b, 0, 0, 3, 2, 2, 1, false, DType::F32),
            Err(FireError::ShapeMismatch(_))
        ));
        assert!(matches!(
            ctx_a.launch_unary(&a, &mut b, 0, 2, UnaryOp::Exp, DType::I32),
            Err(FireError::DTypeMismatch(_))
        ));
        assert!(matches!(
            ctx_a.launch_bitwise_int(
                &a,
                Some(&a),
                &mut b,
                0,
                0,
                2,
                CudaBitwiseOp::And,
                DType::F32
            ),
            Err(FireError::DTypeMismatch(_))
        ));
        assert!(matches!(
            ctx_a.launch_bitwise_int(&a, None, &mut b, 0, 0, 2, CudaBitwiseOp::Or, DType::I32),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            ctx_a.launch_fake_quantize_per_tensor(
                &a,
                &mut b,
                None,
                0,
                2,
                0.0,
                0,
                -128,
                127,
                DType::F32
            ),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            ctx_a.launch_cdist(&a, &a, &mut b, 0, 0, 1, 1, 1, 2, -1.0, DType::F32),
            Err(FireError::InvalidArgument(_))
        ));
        // Logit eps param validation: < 0.0 means None, [0.0, 0.5] clamps, else InvalidArgument.
        assert!(ctx_a
            .launch_special_unary(
                &a,
                &mut b,
                0,
                2,
                CudaSpecialUnaryOp::Logit,
                -1.0,
                DType::F32
            )
            .is_ok());
        assert!(ctx_a
            .launch_special_unary(&a, &mut b, 0, 2, CudaSpecialUnaryOp::Logit, 0.0, DType::F32)
            .is_ok());
        assert!(ctx_a
            .launch_special_unary(&a, &mut b, 0, 2, CudaSpecialUnaryOp::Logit, 0.5, DType::F32)
            .is_ok());
        assert!(matches!(
            ctx_a.launch_special_unary(
                &a,
                &mut b,
                0,
                2,
                CudaSpecialUnaryOp::Logit,
                0.51,
                DType::F32
            ),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            ctx_a.launch_special_unary(
                &a,
                &mut b,
                0,
                2,
                CudaSpecialUnaryOp::Logit,
                f32::INFINITY,
                DType::F32
            ),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            ctx_a.launch_special_unary(
                &a,
                &mut b,
                0,
                2,
                CudaSpecialUnaryOp::Logit,
                f32::NAN,
                DType::F32
            ),
            Err(FireError::InvalidArgument(_))
        ));
        launch_log()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        assert!(matches!(
            ctx_a.launch_unary(&a, &mut b, 0, 100, UnaryOp::Abs, DType::F32),
            Err(FireError::ShapeMismatch(_))
        ));

        // Zero-element launches must succeed without invoking cuLaunchKernel.
        let empty = ctx_a.alloc_zeroed(0).expect("empty");
        let mut empty_out = ctx_a.alloc_zeroed(0).expect("empty_out");
        ctx_a
            .launch_unary(&empty, &mut empty_out, 0, 0, UnaryOp::Relu, DType::F32)
            .expect("zero-elem unary");
        ctx_a
            .launch_matmul_tiled(&empty, &empty, &mut empty_out, 0, 0, 0, 4, 4, 4, DType::F32)
            .expect("zero-batch matmul");
        assert_eq!(
            launch_log().lock().unwrap_or_else(|e| e.into_inner()).len(),
            0
        );
    }

    #[test]
    fn cuda_context_for_ordinal_never_panics_when_cuda_unavailable() {
        let _guard = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let res_oob = cuda_context_for_ordinal(usize::MAX);
        assert!(matches!(res_oob, Err(FireError::BackendUnavailable(_))));
        assert!(existing_cuda_context(usize::MAX).is_none());
        if !crate::cuda::cuda_is_available() {
            assert!(matches!(
                cuda_context_for_ordinal(0),
                Err(FireError::BackendUnavailable(_))
            ));
            assert!(existing_cuda_context(0).is_none());
        }
    }

    #[test]
    fn mock_cuda_context_registry_roundtrip_and_real_math_execution() {
        let _guard = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let test_ord = 777usize;
        let ctx = new_mock_cuda_context(test_ord).expect("mock cuda context");
        let mock_guard = MockCudaContextGuard::install(test_ord, Arc::clone(&ctx));
        assert!(mock_guard.previous().is_none());

        let resolved = cuda_context_for_ordinal(test_ord).expect("resolve installed mock context");
        assert!(Arc::ptr_eq(&ctx, &resolved));

        let x_bytes: Vec<u8> = [1.0f32, -2.0, 3.0, -4.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let x_buf = ctx.alloc_from_bytes(&x_bytes).expect("alloc x");
        let mut out_buf = ctx.alloc_zeroed(16).expect("alloc out");
        ctx.launch_unary(&x_buf, &mut out_buf, 0, 4, UnaryOp::Relu, DType::F32)
            .expect("mock launch_unary");
        let got: Vec<f32> = out_buf
            .copy_to_host_bytes()
            .expect("d2h")
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        assert_eq!(got, vec![1.0, 0.0, 3.0, 0.0]);

        let removed = mock_guard.remove();
        assert!(removed.is_some());
        assert!(existing_cuda_context(test_ord).is_none());
    }

    #[test]
    fn wave13_cuda_17dtype_cast_copy_and_int_ops_execute_natively() {
        let ctx = new_mock_cuda_context(0).expect("mock cuda ctx");
        let sh = fire_types::Shape::new(&[4]);
        let st = fire_types::Strides::contiguous(&sh);

        // 17x17 cast: verify every (src, dst) pair succeeds on mock CUDA without fallback.
        for &src_dt in &DType::ALL {
            let mut raw = vec![0u8; 4 * src_dt.byte_size()];
            for i in 0..4 {
                if src_dt == DType::F32 {
                    raw[i * 4..(i + 1) * 4].copy_from_slice(&(i as f32 + 1.0).to_le_bytes());
                } else if src_dt == DType::I16 {
                    raw[i * 2..(i + 1) * 2].copy_from_slice(&(i as i16 + 1).to_le_bytes());
                } else if src_dt == DType::U16 {
                    raw[i * 2..(i + 1) * 2].copy_from_slice(&(i as u16 + 1).to_le_bytes());
                } else if src_dt == DType::U32 {
                    raw[i * 4..(i + 1) * 4].copy_from_slice(&(i as u32 + 1).to_le_bytes());
                } else if src_dt == DType::U64 {
                    raw[i * 8..(i + 1) * 8].copy_from_slice(&(i as u64 + 1).to_le_bytes());
                }
            }
            let src_buf = StorageBuffer::Cuda(ctx.alloc_from_bytes(&raw).expect("src"));
            let view = TensorView {
                buf: &src_buf,
                shape: &sh,
                strides: &st,
                offset: 0,
                dtype: src_dt,
            };
            for &dst_dt in &DType::ALL {
                let out = ctx.run_cast_dtype(view, dst_dt).expect("17x17 cast");
                assert_eq!(out.len(), 4 * dst_dt.byte_size());
            }
        }

        // I16 unary, binary, bitwise, compare, reduce, where, gather, index_select
        let a_i16: Vec<u8> = [-4i16, 2, -6, 8]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let b_i16: Vec<u8> = [2i16, 3, 2, 1]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let a_buf = ctx.alloc_from_bytes(&a_i16).expect("a_i16");
        let b_buf = ctx.alloc_from_bytes(&b_i16).expect("b_i16");
        let mut out_i16 = ctx.alloc_zeroed(8).expect("out_i16");

        ctx.launch_unary(&a_buf, &mut out_i16, 0, 4, UnaryOp::Abs, DType::I16)
            .expect("i16 abs");
        let abs_vals: Vec<i16> = out_i16
            .read_to_host_bytes()
            .expect("d2h")
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| i16::from_le_bytes(*c))
            .collect();
        assert_eq!(abs_vals, vec![4, 2, 6, 8]);

        ctx.launch_binary_dense(
            &a_buf,
            &b_buf,
            &mut out_i16,
            0,
            0,
            4,
            BinaryOp::Add,
            DType::I16,
        )
        .expect("i16 add");
        let add_vals: Vec<i16> = out_i16
            .read_to_host_bytes()
            .expect("d2h")
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| i16::from_le_bytes(*c))
            .collect();
        assert_eq!(add_vals, vec![-2, 5, -4, 9]);

        ctx.launch_bitwise_int(
            &a_buf,
            Some(&b_buf),
            &mut out_i16,
            0,
            0,
            4,
            CudaBitwiseOp::Xor,
            DType::I16,
        )
        .expect("i16 xor");
        let xor_vals: Vec<i16> = out_i16
            .read_to_host_bytes()
            .expect("d2h")
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| i16::from_le_bytes(*c))
            .collect();
        assert_eq!(xor_vals, vec![-4 ^ 2, 2 ^ 3, -6 ^ 2, 8 ^ 1]);

        let sa = StorageBuffer::Cuda(a_buf);
        let sb = StorageBuffer::Cuda(b_buf);
        let va = TensorView {
            buf: &sa,
            shape: &sh,
            strides: &st,
            offset: 0,
            dtype: DType::I16,
        };
        let vb = TensorView {
            buf: &sb,
            shape: &sh,
            strides: &st,
            offset: 0,
            dtype: DType::I16,
        };
        let cmp = ctx.run_int_compare(va, vb, 2).expect("i16 lt");
        assert_eq!(cmp.read_to_host_bytes().expect("d2h"), vec![1, 1, 1, 0]);

        let sum = ctx
            .run_int_reduce17(va, 0, 0, DType::I64)
            .expect("i16 sum -> i64");
        let sum_bytes = sum.read_to_host_bytes().expect("d2h");
        assert_eq!(
            i64::from_le_bytes([
                sum_bytes[0],
                sum_bytes[1],
                sum_bytes[2],
                sum_bytes[3],
                sum_bytes[4],
                sum_bytes[5],
                sum_bytes[6],
                sum_bytes[7],
            ]),
            0
        );

        let cond_sb = StorageBuffer::Cuda(cmp);
        let vcond = TensorView {
            buf: &cond_sb,
            shape: &sh,
            strides: &st,
            offset: 0,
            dtype: DType::Bool,
        };
        let wh = ctx.run_where17(vcond, va, vb).expect("i16 where");
        let wh_vals: Vec<i16> = wh
            .read_to_host_bytes()
            .expect("d2h")
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| i16::from_le_bytes(*c))
            .collect();
        assert_eq!(wh_vals, vec![-4, 2, -6, 1]);

        let idx_sh = fire_types::Shape::new(&[2]);
        let idx_st = fire_types::Strides::contiguous(&idx_sh);
        let idx_bytes: Vec<u8> = [3i32, 0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let idx_sb = StorageBuffer::Cuda(ctx.alloc_from_bytes(&idx_bytes).expect("idx"));
        let vidx = TensorView {
            buf: &idx_sb,
            shape: &idx_sh,
            strides: &idx_st,
            offset: 0,
            dtype: DType::I32,
        };
        let gath = ctx.run_gather17(va, 0, vidx).expect("i16 gather");
        let gath_vals: Vec<i16> = gath
            .read_to_host_bytes()
            .expect("d2h")
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| i16::from_le_bytes(*c))
            .collect();
        assert_eq!(gath_vals, vec![8, -4]);

        let isel = ctx
            .run_index_select17(va, 0, vidx)
            .expect("i16 index_select");
        let isel_vals: Vec<i16> = isel
            .read_to_host_bytes()
            .expect("d2h")
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| i16::from_le_bytes(*c))
            .collect();
        assert_eq!(isel_vals, vec![8, -4]);
    }

    #[test]
    fn cublas_mixed_f16_to_f32_and_bf16_latch_behavior() {
        let _guard = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let ctx = new_mock_cuda_context(0).expect("mock cuda ctx");

        // Mixed-precision F16 inputs -> F32 output must not overflow F16 max (65504.0):
        // dot([128.0; 8], [128.0; 8]) = 8 * 16384 = 131072.0.
        let h128 = DType::f32_to_f16_bits(128.0).to_le_bytes();
        let mut ab_bytes = Vec::with_capacity(16);
        for _ in 0..8 {
            ab_bytes.extend_from_slice(&h128);
        }
        let a_buf = ctx.alloc_from_bytes(&ab_bytes).expect("a_f16");
        let b_buf = ctx.alloc_from_bytes(&ab_bytes).expect("b_f16");
        let mut c_f32 = ctx.pool.alloc_uninit(4).expect("c_f32");
        ctx.cublas_gemm_row_major_mixed_c(
            &a_buf,
            &b_buf,
            &mut c_f32,
            crate::cuda::CublasGemmParams {
                batch_count: 1,
                m: 1,
                n: 1,
                k: 8,
                a_offset: 0,
                b_offset: 0,
                c_offset: 0,
                trans_a: false,
                trans_b: true,
                lda: 8,
                ldb: 8,
                ldc: 1,
                stride_a: 8,
                stride_b: 8,
                stride_c: 1,
                alpha: 1.0,
                beta: 0.0,
                dtype: DType::F16,
            },
            DType::F32,
        )
        .expect("mixed F16->F32 GEMM");
        let out_bytes = c_f32.read_to_host_bytes().expect("d2h c_f32");
        let out_val = f32::from_le_bytes([out_bytes[0], out_bytes[1], out_bytes[2], out_bytes[3]]);
        assert!(
            (out_val - 131_072.0).abs() < 1e-2,
            "expected 131072.0 in F32 output, got {out_val}"
        );

        // Normal mock BF16 GEMM succeeds directly and must NOT latch `bf16_gemm_ex_unsupported`.
        let bf2 = DType::f32_to_bf16_bits(2.0).to_le_bytes();
        let mut bf_bytes = Vec::with_capacity(8);
        for _ in 0..4 {
            bf_bytes.extend_from_slice(&bf2);
        }
        let a_bf = ctx.alloc_from_bytes(&bf_bytes).expect("a_bf16");
        let mut c_bf = ctx.pool.alloc_uninit(8).expect("c_bf16");
        ctx.cublas_gemm_row_major(
            &a_bf,
            &a_bf,
            &mut c_bf,
            crate::cuda::CublasGemmParams {
                batch_count: 1,
                m: 2,
                n: 2,
                k: 2,
                a_offset: 0,
                b_offset: 0,
                c_offset: 0,
                trans_a: false,
                trans_b: true,
                lda: 2,
                ldb: 2,
                ldc: 2,
                stride_a: 4,
                stride_b: 4,
                stride_c: 4,
                alpha: 1.0,
                beta: 0.0,
                dtype: DType::BF16,
            },
        )
        .expect("mock bf16 gemm");
        assert!(
            !ctx.bf16_gemm_ex_unsupported
                .load(std::sync::atomic::Ordering::Relaxed),
            "successful BF16 GemmEx must not latch bf16_gemm_ex_unsupported"
        );
    }
}
