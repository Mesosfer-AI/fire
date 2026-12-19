//! Core elementwise, matmul, normalization, reduction, quantization, special-math,
//! bitwise, searchsorted, and masked-reduction CUDA kernel launchers.

use fire_types::{DType, FireError, FireResult};

use super::{
    arg_ptr, checked_elem_bytes, checked_range_bytes, checked_u32, checked_u64,
    grid_1d_block as grid_1d, grid_2d, BLOCK_1D, TILE_2D,
};
use crate::cuda::kernels::{
    cuda_binary_op_code, cuda_float_dtype_code, cuda_unary_op_code, CUDA_BINARY_SRC,
    CUDA_MATMUL_SRC, CUDA_RMS_NORM_SRC, CUDA_SOFTMAX_SRC, CUDA_UNARY_SRC,
};
use crate::cuda::kernels_core_ext::{
    cuda_int_dtype_code, CudaBitwiseOp, CudaMaskedReduceOp, CudaReduceOp, CudaSpecialBinaryOp,
    CudaSpecialUnaryOp, CUDA_BITWISE_INT_SRC, CUDA_CDIST_FWD_SRC,
    CUDA_FAKE_QUANTIZE_PER_TENSOR_SRC, CUDA_INT4_LINEAR_SRC, CUDA_LAYER_NORM_FWD_SRC,
    CUDA_MASKED_REDUCE_SRC, CUDA_NF4_LINEAR_SRC, CUDA_REDUCE_AXIS_SRC, CUDA_SEARCHSORTED_SRC,
    CUDA_SPECIAL_BINARY_SRC, CUDA_SPECIAL_UNARY_SRC,
};
use crate::cuda::kernels_moe_dtype17::{cuda_wave13_dtype17_code, CUDA_WAVE13_RENORM_LP_SRC};
use crate::cuda::nvrtc::PtxCacheHit;
use crate::cuda::pool::CudaBuffer;
use crate::cuda::CudaContext;
use crate::{BinaryOp, UnaryOp};

impl CudaContext {
    #[inline]
    pub(super) fn ensure_pool(&self, buf: &CudaBuffer, op: &str, label: &str) -> FireResult<()> {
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
    pub(super) fn ensure_buf_capacity(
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
}
