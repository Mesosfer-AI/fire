//! Core elementwise, tiled matmul, softmax, normalization, and axis-reduction CUDA launchers.

use fire_types::{DType, FireError, FireResult};

use super::super::{
    arg_ptr, checked_elem_bytes, checked_range_bytes, checked_u32, checked_u64,
    grid_1d_block as grid_1d, grid_2d, BLOCK_1D, TILE_2D,
};
use crate::cuda::kernels::{
    cuda_binary_op_code, cuda_float_dtype_code, cuda_unary_op_code, CUDA_BINARY_SRC,
    CUDA_MATMUL_SRC, CUDA_RMS_NORM_SRC, CUDA_SOFTMAX_SRC, CUDA_UNARY_SRC,
};
use crate::cuda::kernels_core_ext::{CudaReduceOp, CUDA_LAYER_NORM_FWD_SRC, CUDA_REDUCE_AXIS_SRC};
use crate::cuda::kernels_moe_dtype17::{cuda_wave13_dtype17_code, CUDA_WAVE13_RENORM_LP_SRC};
use crate::cuda::nvrtc::PtxCacheHit;
use crate::cuda::pool::CudaBuffer;
use crate::cuda::CudaContext;
use crate::{BinaryOp, UnaryOp};

impl CudaContext {
    #[inline]
    pub(in crate::cuda::ops_dispatch) fn ensure_pool(
        &self,
        buf: &CudaBuffer,
        op: &str,
        label: &str,
    ) -> FireResult<()> {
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
    pub(in crate::cuda::ops_dispatch) fn ensure_buf_capacity(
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
}
