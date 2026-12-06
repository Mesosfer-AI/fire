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
use crate::cuda::nvrtc::PtxCacheHit;
use crate::cuda::pool::CudaBuffer;
use crate::cuda::CudaContext;
use crate::{BinaryOp, UnaryOp};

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
/// Returns `Err(FireError::BackendUnavailable(_))` cleanly whenever CUDA drivers or the requested
/// device ordinal are unavailable on the current host, without panicking or poisoning cache state.
pub fn cuda_context_for_ordinal(ordinal: usize) -> FireResult<Arc<CudaContext>> {
    // Fast-path check against cached discovery so unavailable hosts never re-probe `dlopen`.
    if crate::cuda::cuda_device_info(ordinal).is_none() {
        return Err(FireError::BackendUnavailable(format!(
            "CUDA device cuda:{ordinal} is not available on this host"
        )));
    }
    if let Some(existing) = existing_cuda_context(ordinal) {
        return Ok(existing);
    }

    let created = CudaContext::try_new(ordinal)?;
    let registry = CUDA_CONTEXT_REGISTRY.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = registry.lock().unwrap_or_else(|e| e.into_inner());
    let entry = guard.entry(ordinal).or_insert(created);
    Ok(Arc::clone(entry))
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

    /// Launches `fire_cuda_unary` over `n` contiguous floating-point elements.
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
        let mut dtype_code = cuda_float_dtype_code(dtype)?;
        let elem_bytes = dtype.byte_size();
        let x_req = checked_range_bytes(x_offset, n, elem_bytes, OP, "x")?;
        let out_req = checked_elem_bytes(n, elem_bytes, OP, "out")?;
        self.ensure_buf_capacity(x, x_req, OP, "x")?;
        self.ensure_buf_capacity(out, out_req, OP, "out")?;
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

    /// Launches `fire_cuda_binary_dense` over `n` contiguous floating-point elements.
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

        let grid = grid_1d(rows, BLOCK_1D, OP)?;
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

    /// Launches `fire_cuda_reduce_axis` (`Sum`/`Mean`/`Var`/`Max`/`Min`) along `axis`.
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
        assert!(SYNC_COUNTER.load(Ordering::Relaxed) >= 18);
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
            ctx_a.launch_unary(&a, &mut b, 0, 2, UnaryOp::Neg, DType::I32),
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
        let res_oob = cuda_context_for_ordinal(usize::MAX);
        assert!(matches!(res_oob, Err(FireError::BackendUnavailable(_))));
        assert!(existing_cuda_context(usize::MAX).is_none());
        if !crate::cuda::cuda_is_available() {
            assert!(matches!(
                cuda_context_for_ordinal(0),
                Err(FireError::BackendUnavailable(_))
            ));
            assert!(existing_cuda_context(0).is_none());
            assert!(existing_cuda_contexts().is_empty());
        }
    }
}
