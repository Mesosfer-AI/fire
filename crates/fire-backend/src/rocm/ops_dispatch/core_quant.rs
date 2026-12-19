//! Core & quantization HIP kernel launchers on [`RocmContext`] (elementwise, GEMM, softmax,
//! norms, reductions, Int4/NF4/fake-quant, cdist, special math, bitwise, searchsorted,
//! masked reduce, and 17-dtype cast/copy/compare/reduce/where/gather).

use std::ffi::c_void;
use std::ptr;

use fire_types::{DType, FireError, FireResult};

use super::{
    checked_grid_1d, checked_grid_tile, checked_u32, checked_u64, require_elem_capacity,
    require_pool, validate_rocm_view_bounds, RocmBitwiseOp, RocmMaskedReduceOp,
    RocmSpecialBinaryOp, RocmSpecialUnaryOp, BLOCK_1D, TILE_2D,
};
use crate::rocm::driver::HipDevicePtr;
use crate::rocm::hiprtc::HsacoCacheHit;
use crate::rocm::kernels::{
    rocm_binary_op_code, rocm_float_dtype_code, rocm_reduce_op_code, rocm_unary_op_code,
    HIP_BINARY_SRC, HIP_MATMUL_SRC, HIP_NORM_EXT_SRC, HIP_QUANT_SRC, HIP_REDUCE_SRC,
    HIP_RMS_NORM_SRC, HIP_SOFTMAX_SRC, HIP_SPECIAL_BITWISE_MASKED_SRC, HIP_TENSOR_OPS_SRC,
    HIP_UNARY_SRC,
};
use crate::rocm::kernels_moe_dtype17::{wave13_dtype17_code, HIP_WAVE13_DTYPE17_OPS_SRC};
use crate::rocm::pool::RocmBuffer;
use crate::rocm::RocmContext;
use crate::{BinaryOp, ReduceOp, TensorView, UnaryOp};

impl RocmContext {
    /// Copies all logical bytes from `buf` on this ROCm context's pool to host memory.
    pub fn copy_to_host_bytes(&self, buf: &RocmBuffer) -> FireResult<Vec<u8>> {
        require_pool(self, buf, "RocmContext::copy_to_host_bytes", "buf")?;
        buf.read_to_host_bytes()
    }

    /// Overwrites all logical bytes of `buf` on this ROCm context's pool from `data`.
    pub fn write_from_host_bytes(&self, buf: &mut RocmBuffer, data: &[u8]) -> FireResult<()> {
        require_pool(self, buf, "RocmContext::write_from_host_bytes", "buf")?;
        buf.write_from_host_bytes(data)
    }

    /// Launches `fire_hip_unary` (float) or `fire_hip_int_unary17_kernel` (integer including `I16`/`U16`/`U32`/`U64`)
    /// on `x[x_offset..x_offset+n] -> out[0..n]`.
    pub fn launch_unary(
        &self,
        x: &RocmBuffer,
        out: &mut RocmBuffer,
        x_offset: usize,
        n: usize,
        op: UnaryOp,
        dtype: DType,
    ) -> FireResult<HsacoCacheHit> {
        const OP: &str = "RocmContext::launch_unary";
        let elem_bytes = dtype.byte_size();
        require_pool(self, x, OP, "x")?;
        require_pool(self, out, OP, "out")?;
        require_elem_capacity(x, x_offset, n, elem_bytes, OP, "x")?;
        require_elem_capacity(out, 0, n, elem_bytes, OP, "out")?;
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
                return Ok(HsacoCacheHit::Memory);
            }
            let mut x_ptr: HipDevicePtr = x.device_ptr();
            let mut out_ptr: HipDevicePtr = out.device_ptr();
            let mut x_off_u64 = checked_u64(x_offset, OP, "x_offset")?;
            let mut n_u64 = checked_u64(n, OP, "n")?;
            let mut op_code = rocm_unary_op_code(op);
            let mut dt_code = wave13_dtype17_code(dtype);
            let grid_x = checked_grid_1d(n, OP)?;
            let mut args: [*mut c_void; 6] = [
                (&mut x_ptr as *mut HipDevicePtr).cast(),
                (&mut out_ptr as *mut HipDevicePtr).cast(),
                (&mut x_off_u64 as *mut u64).cast(),
                (&mut n_u64 as *mut u64).cast(),
                (&mut op_code as *mut u32).cast(),
                (&mut dt_code as *mut i32).cast(),
            ];
            // SAFETY: `args` matches `fire_hip_int_unary17_kernel` in `HIP_WAVE13_DTYPE17_OPS_SRC`;
            // buffers were verified for pool ownership and byte capacity above.
            return unsafe {
                self.launch_cached_kernel(
                    "fire_hip_int_unary17_kernel",
                    HIP_WAVE13_DTYPE17_OPS_SRC,
                    &[],
                    [grid_x, 1, 1],
                    [BLOCK_1D, 1, 1],
                    0,
                    &mut args,
                )
            };
        }
        let mut dtype_code = rocm_float_dtype_code(dtype)?;
        if n == 0 {
            return Ok(HsacoCacheHit::Memory);
        }

        let mut x_ptr: HipDevicePtr = x.device_ptr();
        let mut out_ptr: HipDevicePtr = out.device_ptr();
        let mut x_off_u64 = checked_u64(x_offset, OP, "x_offset")?;
        let mut n_u64 = checked_u64(n, OP, "n")?;
        let mut op_code = rocm_unary_op_code(op);
        let grid_x = checked_grid_1d(n, OP)?;

        let mut args: [*mut c_void; 6] = [
            (&mut x_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut x_off_u64 as *mut u64).cast(),
            (&mut n_u64 as *mut u64).cast(),
            (&mut op_code as *mut u32).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_unary` signature in `HIP_UNARY_SRC`; buffers were
        // verified for pool ownership and byte capacity above.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_unary",
                HIP_UNARY_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )
        }
    }

    /// Launches `fire_hip_binary_dense` (float) or `fire_hip_int_binary17_kernel` (integer
    /// including `I16`/`U16`/`U32`/`U64`) on `a[a_off..a_off+n] op b[b_off..b_off+n] -> out[0..n]`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_binary_dense(
        &self,
        a: &RocmBuffer,
        b: &RocmBuffer,
        out: &mut RocmBuffer,
        a_offset: usize,
        b_offset: usize,
        n: usize,
        op: BinaryOp,
        dtype: DType,
    ) -> FireResult<HsacoCacheHit> {
        const OP: &str = "RocmContext::launch_binary_dense";
        let elem_bytes = dtype.byte_size();
        require_pool(self, a, OP, "a")?;
        require_pool(self, b, OP, "b")?;
        require_pool(self, out, OP, "out")?;
        require_elem_capacity(a, a_offset, n, elem_bytes, OP, "a")?;
        require_elem_capacity(b, b_offset, n, elem_bytes, OP, "b")?;
        require_elem_capacity(out, 0, n, elem_bytes, OP, "out")?;
        if dtype.is_integer() {
            if n == 0 {
                return Ok(HsacoCacheHit::Memory);
            }
            let mut a_ptr = a.device_ptr();
            let mut b_ptr = b.device_ptr();
            let mut out_ptr = out.device_ptr();
            let mut a_off_u64 = checked_u64(a_offset, OP, "a_offset")?;
            let mut b_off_u64 = checked_u64(b_offset, OP, "b_offset")?;
            let mut n_u64 = checked_u64(n, OP, "n")?;
            let mut op_code = rocm_binary_op_code(op);
            let mut dt_code = wave13_dtype17_code(dtype);
            let grid_x = checked_grid_1d(n, OP)?;
            let mut args: [*mut c_void; 8] = [
                (&mut a_ptr as *mut HipDevicePtr).cast(),
                (&mut b_ptr as *mut HipDevicePtr).cast(),
                (&mut out_ptr as *mut HipDevicePtr).cast(),
                (&mut a_off_u64 as *mut u64).cast(),
                (&mut b_off_u64 as *mut u64).cast(),
                (&mut n_u64 as *mut u64).cast(),
                (&mut op_code as *mut u32).cast(),
                (&mut dt_code as *mut i32).cast(),
            ];
            // SAFETY: `args` matches `fire_hip_int_binary17_kernel` in `HIP_WAVE13_DTYPE17_OPS_SRC`;
            // buffers were verified for pool ownership and byte capacity above.
            return unsafe {
                self.launch_cached_kernel(
                    "fire_hip_int_binary17_kernel",
                    HIP_WAVE13_DTYPE17_OPS_SRC,
                    &[],
                    [grid_x, 1, 1],
                    [BLOCK_1D, 1, 1],
                    0,
                    &mut args,
                )
            };
        }
        let mut dtype_code = rocm_float_dtype_code(dtype)?;
        if n == 0 {
            return Ok(HsacoCacheHit::Memory);
        }

        let mut a_ptr = a.device_ptr();
        let mut b_ptr = b.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut a_off_u64 = checked_u64(a_offset, OP, "a_offset")?;
        let mut b_off_u64 = checked_u64(b_offset, OP, "b_offset")?;
        let mut n_u64 = checked_u64(n, OP, "n")?;
        let mut op_code = rocm_binary_op_code(op);
        let grid_x = checked_grid_1d(n, OP)?;

        let mut args: [*mut c_void; 8] = [
            (&mut a_ptr as *mut HipDevicePtr).cast(),
            (&mut b_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut a_off_u64 as *mut u64).cast(),
            (&mut b_off_u64 as *mut u64).cast(),
            (&mut n_u64 as *mut u64).cast(),
            (&mut op_code as *mut u32).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_binary_dense` signature in `HIP_BINARY_SRC`; buffers
        // were verified for pool ownership and byte capacity above.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_binary_dense",
                HIP_BINARY_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )
        }
    }

    /// Launches `fire_hip_matmul_tiled` for batched row-major `[batch, m, k] @ [batch, k, n] -> [batch, m, n]`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_matmul_tiled(
        &self,
        a: &RocmBuffer,
        b: &RocmBuffer,
        c: &mut RocmBuffer,
        a_offset: usize,
        b_offset: usize,
        batch: usize,
        m: usize,
        k: usize,
        n: usize,
        dtype: DType,
    ) -> FireResult<HsacoCacheHit> {
        const OP: &str = "RocmContext::launch_matmul_tiled";
        let mut dtype_code = rocm_float_dtype_code(dtype)?;
        let elem_bytes = dtype.byte_size();
        require_pool(self, a, OP, "a")?;
        require_pool(self, b, OP, "b")?;
        require_pool(self, c, OP, "c")?;

        let a_elems = batch
            .checked_mul(m)
            .and_then(|v| v.checked_mul(k))
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: A dims overflow usize")))?;
        let b_elems = batch
            .checked_mul(k)
            .and_then(|v| v.checked_mul(n))
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: B dims overflow usize")))?;
        let c_elems = batch
            .checked_mul(m)
            .and_then(|v| v.checked_mul(n))
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: C dims overflow usize")))?;

        require_elem_capacity(a, a_offset, a_elems, elem_bytes, OP, "a")?;
        require_elem_capacity(b, b_offset, b_elems, elem_bytes, OP, "b")?;
        require_elem_capacity(c, 0, c_elems, elem_bytes, OP, "c")?;

        if batch == 0 || m == 0 || n == 0 {
            return Ok(HsacoCacheHit::Memory);
        }

        let mut a_ptr = a.device_ptr();
        let mut b_ptr = b.device_ptr();
        let mut c_ptr = c.device_ptr();
        let mut a_off_u64 = checked_u64(a_offset, OP, "a_offset")?;
        let mut b_off_u64 = checked_u64(b_offset, OP, "b_offset")?;
        let mut batch_u32 = checked_u32(batch, OP, "batch")?;
        let mut m_u32 = checked_u32(m, OP, "m")?;
        let mut k_u32 = checked_u32(k, OP, "k")?;
        let mut n_u32 = checked_u32(n, OP, "n")?;
        let grid_x = checked_grid_tile(n_u32, OP)?;
        let grid_y = checked_grid_tile(m_u32, OP)?;

        let mut args: [*mut c_void; 10] = [
            (&mut a_ptr as *mut HipDevicePtr).cast(),
            (&mut b_ptr as *mut HipDevicePtr).cast(),
            (&mut c_ptr as *mut HipDevicePtr).cast(),
            (&mut a_off_u64 as *mut u64).cast(),
            (&mut b_off_u64 as *mut u64).cast(),
            (&mut batch_u32 as *mut u32).cast(),
            (&mut m_u32 as *mut u32).cast(),
            (&mut k_u32 as *mut u32).cast(),
            (&mut n_u32 as *mut u32).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_matmul_tiled` signature in `HIP_MATMUL_SRC`; buffers
        // were verified for pool ownership and byte capacity above.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_matmul_tiled",
                HIP_MATMUL_SRC,
                &[],
                [grid_x, grid_y, batch_u32],
                [TILE_2D, TILE_2D, 1],
                0,
                &mut args,
            )
        }
    }

    /// Launches `fire_hip_softmax` (`softmax` or `log_softmax` along `[outer, axis, inner]`).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_softmax(
        &self,
        x: &RocmBuffer,
        out: &mut RocmBuffer,
        x_offset: usize,
        outer: usize,
        axis: usize,
        inner: usize,
        log_mode: bool,
        dtype: DType,
    ) -> FireResult<HsacoCacheHit> {
        const OP: &str = "RocmContext::launch_softmax";
        let mut dtype_code = rocm_float_dtype_code(dtype)?;
        let elem_bytes = dtype.byte_size();
        require_pool(self, x, OP, "x")?;
        require_pool(self, out, OP, "out")?;

        let total_elems = outer
            .checked_mul(axis)
            .and_then(|v| v.checked_mul(inner))
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: dims overflow usize")))?;
        require_elem_capacity(x, x_offset, total_elems, elem_bytes, OP, "x")?;
        require_elem_capacity(out, 0, total_elems, elem_bytes, OP, "out")?;

        let slices = outer
            .checked_mul(inner)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: slices overflow usize")))?;
        if slices == 0 || axis == 0 {
            return Ok(HsacoCacheHit::Memory);
        }

        let mut x_ptr = x.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut x_off_u64 = checked_u64(x_offset, OP, "x_offset")?;
        let mut outer_u64 = checked_u64(outer, OP, "outer")?;
        let mut axis_u64 = checked_u64(axis, OP, "axis")?;
        let mut inner_u64 = checked_u64(inner, OP, "inner")?;
        let mut log_i32 = i32::from(log_mode);
        let grid_x = checked_grid_1d(slices, OP)?;

        let mut args: [*mut c_void; 8] = [
            (&mut x_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut x_off_u64 as *mut u64).cast(),
            (&mut outer_u64 as *mut u64).cast(),
            (&mut axis_u64 as *mut u64).cast(),
            (&mut inner_u64 as *mut u64).cast(),
            (&mut log_i32 as *mut i32).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_softmax` signature in `HIP_SOFTMAX_SRC`; buffers were
        // verified for pool ownership and byte capacity above.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_softmax",
                HIP_SOFTMAX_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )
        }
    }

    /// Launches `fire_hip_rms_norm` over `[rows, dim]` with optional affine `weight[dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_rms_norm(
        &self,
        x: &RocmBuffer,
        weight: Option<&RocmBuffer>,
        out: &mut RocmBuffer,
        x_offset: usize,
        w_offset: usize,
        rows: usize,
        dim: usize,
        eps: f32,
        dtype: DType,
    ) -> FireResult<HsacoCacheHit> {
        const OP: &str = "RocmContext::launch_rms_norm";
        let mut dtype_code = rocm_float_dtype_code(dtype)?;
        let elem_bytes = dtype.byte_size();
        require_pool(self, x, OP, "x")?;
        require_pool(self, out, OP, "out")?;

        let total_elems = rows
            .checked_mul(dim)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: rows*dim overflows usize")))?;
        require_elem_capacity(x, x_offset, total_elems, elem_bytes, OP, "x")?;
        require_elem_capacity(out, 0, total_elems, elem_bytes, OP, "out")?;

        let (mut w_ptr, mut has_weight): (HipDevicePtr, i32) = if let Some(w) = weight {
            require_pool(self, w, OP, "weight")?;
            require_elem_capacity(w, w_offset, dim, elem_bytes, OP, "weight")?;
            (w.device_ptr(), 1)
        } else {
            (ptr::null_mut(), 0)
        };

        if rows == 0 || dim == 0 {
            return Ok(HsacoCacheHit::Memory);
        }

        let mut x_ptr = x.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut x_off_u64 = checked_u64(x_offset, OP, "x_offset")?;
        let mut w_off_u64 = checked_u64(w_offset, OP, "w_offset")?;
        let mut rows_u64 = checked_u64(rows, OP, "rows")?;
        let mut dim_u64 = checked_u64(dim, OP, "dim")?;
        let mut eps_val = eps;
        let grid_x = checked_grid_1d(rows, OP)?;

        let mut args: [*mut c_void; 10] = [
            (&mut x_ptr as *mut HipDevicePtr).cast(),
            (&mut w_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut x_off_u64 as *mut u64).cast(),
            (&mut w_off_u64 as *mut u64).cast(),
            (&mut rows_u64 as *mut u64).cast(),
            (&mut dim_u64 as *mut u64).cast(),
            (&mut eps_val as *mut f32).cast(),
            (&mut has_weight as *mut i32).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_rms_norm` signature in `HIP_RMS_NORM_SRC`; buffers were
        // verified for pool ownership and byte capacity above.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_rms_norm",
                HIP_RMS_NORM_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )
        }
    }

    /// Launches `fire_hip_layer_norm_fwd` over dense zero-offset `[rows, dim]` with optional
    /// affine `weight`/`bias` and optional `f32` `mean_out`/`rstd_out` buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_layer_norm(
        &self,
        x: &RocmBuffer,
        weight: Option<&RocmBuffer>,
        bias: Option<&RocmBuffer>,
        out: &mut RocmBuffer,
        mean_out: Option<&mut RocmBuffer>,
        rstd_out: Option<&mut RocmBuffer>,
        rows: usize,
        dim: usize,
        eps: f32,
        dtype: DType,
    ) -> FireResult<HsacoCacheHit> {
        const OP: &str = "RocmContext::launch_layer_norm";
        let mut dtype_code = rocm_float_dtype_code(dtype)?;
        let elem_bytes = dtype.byte_size();
        require_pool(self, x, OP, "x")?;
        require_pool(self, out, OP, "out")?;

        let total_elems = rows
            .checked_mul(dim)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: rows*dim overflows usize")))?;
        require_elem_capacity(x, 0, total_elems, elem_bytes, OP, "x")?;
        require_elem_capacity(out, 0, total_elems, elem_bytes, OP, "out")?;

        let (mut w_ptr, mut has_weight): (HipDevicePtr, i32) = if let Some(w) = weight {
            require_pool(self, w, OP, "weight")?;
            require_elem_capacity(w, 0, dim, elem_bytes, OP, "weight")?;
            (w.device_ptr(), 1)
        } else {
            (ptr::null_mut(), 0)
        };
        let (mut b_ptr, mut has_bias): (HipDevicePtr, i32) = if let Some(b) = bias {
            require_pool(self, b, OP, "bias")?;
            require_elem_capacity(b, 0, dim, elem_bytes, OP, "bias")?;
            (b.device_ptr(), 1)
        } else {
            (ptr::null_mut(), 0)
        };
        let mut mean_ptr: HipDevicePtr = if let Some(m) = mean_out {
            require_pool(self, m, OP, "mean_out")?;
            require_elem_capacity(m, 0, rows, 4, OP, "mean_out")?;
            m.device_ptr()
        } else {
            ptr::null_mut()
        };
        let mut rstd_ptr: HipDevicePtr = if let Some(r) = rstd_out {
            require_pool(self, r, OP, "rstd_out")?;
            require_elem_capacity(r, 0, rows, 4, OP, "rstd_out")?;
            r.device_ptr()
        } else {
            ptr::null_mut()
        };

        if rows == 0 || dim == 0 {
            return Ok(HsacoCacheHit::Memory);
        }

        let mut x_ptr = x.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut rows_u64 = checked_u64(rows, OP, "rows")?;
        let mut dim_u64 = checked_u64(dim, OP, "dim")?;
        let mut eps_val = eps;
        let grid_x = checked_grid_1d(rows, OP)?;

        let mut args: [*mut c_void; 12] = [
            (&mut x_ptr as *mut HipDevicePtr).cast(),
            (&mut w_ptr as *mut HipDevicePtr).cast(),
            (&mut b_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut mean_ptr as *mut HipDevicePtr).cast(),
            (&mut rstd_ptr as *mut HipDevicePtr).cast(),
            (&mut rows_u64 as *mut u64).cast(),
            (&mut dim_u64 as *mut u64).cast(),
            (&mut eps_val as *mut f32).cast(),
            (&mut has_weight as *mut i32).cast(),
            (&mut has_bias as *mut i32).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_layer_norm_fwd` signature in `HIP_NORM_EXT_SRC`;
        // buffers were verified for pool ownership and byte capacity above.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_layer_norm_fwd",
                HIP_NORM_EXT_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )
        }
    }

    /// Launches `fire_hip_reduce_axis` (float) or `fire_hip_int_reduce17_kernel` (integer including
    /// `I16`/`U16`/`U32`/`U64` for `Sum`/`Max`) reducing `[outer, axis, inner] -> [outer, inner]`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_reduce_axis(
        &self,
        x: &RocmBuffer,
        out: &mut RocmBuffer,
        x_offset: usize,
        outer: usize,
        axis: usize,
        inner: usize,
        op: ReduceOp,
        dtype: DType,
    ) -> FireResult<HsacoCacheHit> {
        const OP: &str = "RocmContext::launch_reduce_axis";
        let elem_bytes = dtype.byte_size();
        require_pool(self, x, OP, "x")?;
        require_pool(self, out, OP, "out")?;

        let slices = outer
            .checked_mul(inner)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: slices overflow usize")))?;
        let in_elems = slices.checked_mul(axis).ok_or_else(|| {
            FireError::InvalidArgument(format!("{OP}: input dims overflow usize"))
        })?;
        require_elem_capacity(x, x_offset, in_elems, elem_bytes, OP, "x")?;
        require_elem_capacity(out, 0, slices, elem_bytes, OP, "out")?;

        if dtype.is_integer() {
            let mut int_op: u32 = match op {
                ReduceOp::Sum => 0,
                ReduceOp::Max => 2,
                other => {
                    return Err(FireError::DTypeMismatch(format!(
                        "{OP}: integer dtype {dtype} does not support reduction {other:?}"
                    )));
                }
            };
            if slices == 0 {
                return Ok(HsacoCacheHit::Memory);
            }
            if axis == 0 && op == ReduceOp::Max {
                return Err(FireError::InvalidArgument(format!(
                    "{OP}: axis must be > 0 for HIP integer max reduction"
                )));
            }
            let mut x_ptr = x.device_ptr();
            let mut out_ptr = out.device_ptr();
            let mut x_off_u64 = checked_u64(x_offset, OP, "x_offset")?;
            let mut outer_u64 = checked_u64(outer, OP, "outer")?;
            let mut axis_u64 = checked_u64(axis, OP, "axis")?;
            let mut inner_u64 = checked_u64(inner, OP, "inner")?;
            let mut dt_code = wave13_dtype17_code(dtype);
            let mut out_dt_code = dt_code;
            let grid_x = checked_grid_1d(slices, OP)?;
            let mut args: [*mut c_void; 9] = [
                (&mut x_ptr as *mut HipDevicePtr).cast(),
                (&mut out_ptr as *mut HipDevicePtr).cast(),
                (&mut x_off_u64 as *mut u64).cast(),
                (&mut outer_u64 as *mut u64).cast(),
                (&mut axis_u64 as *mut u64).cast(),
                (&mut inner_u64 as *mut u64).cast(),
                (&mut int_op as *mut u32).cast(),
                (&mut dt_code as *mut i32).cast(),
                (&mut out_dt_code as *mut i32).cast(),
            ];
            // SAFETY: `args` matches `fire_hip_int_reduce17_kernel` in `HIP_WAVE13_DTYPE17_OPS_SRC`;
            // buffers were verified for pool ownership and byte capacity above.
            return unsafe {
                self.launch_cached_kernel(
                    "fire_hip_int_reduce17_kernel",
                    HIP_WAVE13_DTYPE17_OPS_SRC,
                    &[],
                    [grid_x, 1, 1],
                    [BLOCK_1D, 1, 1],
                    0,
                    &mut args,
                )
            };
        }

        let mut dtype_code = rocm_float_dtype_code(dtype)?;
        if slices == 0 {
            return Ok(HsacoCacheHit::Memory);
        }
        if axis == 0 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: axis must be > 0 for HIP axis reduction kernel"
            )));
        }

        let mut x_ptr = x.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut x_off_u64 = checked_u64(x_offset, OP, "x_offset")?;
        let mut outer_u64 = checked_u64(outer, OP, "outer")?;
        let mut axis_u64 = checked_u64(axis, OP, "axis")?;
        let mut inner_u64 = checked_u64(inner, OP, "inner")?;
        let mut op_code = rocm_reduce_op_code(op);
        let grid_x = checked_grid_1d(slices, OP)?;

        let mut args: [*mut c_void; 8] = [
            (&mut x_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut x_off_u64 as *mut u64).cast(),
            (&mut outer_u64 as *mut u64).cast(),
            (&mut axis_u64 as *mut u64).cast(),
            (&mut inner_u64 as *mut u64).cast(),
            (&mut op_code as *mut u32).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_reduce_axis` signature in `HIP_REDUCE_SRC`; buffers
        // were verified for pool ownership and byte capacity above.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_reduce_axis",
                HIP_REDUCE_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )
        }
    }

    /// Launches `fire_hip_int4_linear` (`[m, k] @ W_int4[n, k]^T + bias -> [m, n]`).
    ///
    /// Note: `zeros` (if provided) holds `f32` per-group zero points matching `HIP_QUANT_SRC`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_int4_linear(
        &self,
        x: &RocmBuffer,
        w_packed: &RocmBuffer,
        scales: &RocmBuffer,
        zeros: Option<&RocmBuffer>,
        bias: Option<&RocmBuffer>,
        out: &mut RocmBuffer,
        m: usize,
        k: usize,
        n: usize,
        group_size: usize,
        dtype: DType,
    ) -> FireResult<HsacoCacheHit> {
        const OP: &str = "RocmContext::launch_int4_linear";
        let mut dtype_code = rocm_float_dtype_code(dtype)?;
        let elem_bytes = dtype.byte_size();
        if group_size == 0 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: group_size must be > 0"
            )));
        }
        require_pool(self, x, OP, "x")?;
        require_pool(self, w_packed, OP, "w_packed")?;
        require_pool(self, scales, OP, "scales")?;
        require_pool(self, out, OP, "out")?;

        let packed_k = k.div_ceil(2);
        let groups_per_row = k.div_ceil(group_size);
        let x_elems = m
            .checked_mul(k)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: m*k overflows usize")))?;
        let w_bytes = n.checked_mul(packed_k).ok_or_else(|| {
            FireError::InvalidArgument(format!("{OP}: n*packed_k overflows usize"))
        })?;
        let g_elems = n.checked_mul(groups_per_row).ok_or_else(|| {
            FireError::InvalidArgument(format!("{OP}: n*groups_per_row overflows usize"))
        })?;
        let out_elems = m
            .checked_mul(n)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: m*n overflows usize")))?;

        require_elem_capacity(x, 0, x_elems, elem_bytes, OP, "x")?;
        require_elem_capacity(w_packed, 0, w_bytes, 1, OP, "w_packed")?;
        require_elem_capacity(scales, 0, g_elems, 4, OP, "scales")?;
        require_elem_capacity(out, 0, out_elems, elem_bytes, OP, "out")?;

        let (mut z_ptr, mut has_zeros): (HipDevicePtr, i32) = if let Some(z) = zeros {
            require_pool(self, z, OP, "zeros")?;
            require_elem_capacity(z, 0, g_elems, 4, OP, "zeros")?;
            (z.device_ptr(), 1)
        } else {
            (ptr::null_mut(), 0)
        };
        let (mut b_ptr, mut has_bias): (HipDevicePtr, i32) = if let Some(b) = bias {
            require_pool(self, b, OP, "bias")?;
            require_elem_capacity(b, 0, n, elem_bytes, OP, "bias")?;
            (b.device_ptr(), 1)
        } else {
            (ptr::null_mut(), 0)
        };

        if m == 0 || n == 0 {
            return Ok(HsacoCacheHit::Memory);
        }

        let mut x_ptr = x.device_ptr();
        let mut w_ptr = w_packed.device_ptr();
        let mut s_ptr = scales.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut m_u32 = checked_u32(m, OP, "m")?;
        let mut k_u32 = checked_u32(k, OP, "k")?;
        let mut n_u32 = checked_u32(n, OP, "n")?;
        let mut g_u32 = checked_u32(group_size, OP, "group_size")?;
        let grid_x = checked_grid_tile(n_u32, OP)?;
        let grid_y = checked_grid_tile(m_u32, OP)?;

        let mut args: [*mut c_void; 13] = [
            (&mut x_ptr as *mut HipDevicePtr).cast(),
            (&mut w_ptr as *mut HipDevicePtr).cast(),
            (&mut s_ptr as *mut HipDevicePtr).cast(),
            (&mut z_ptr as *mut HipDevicePtr).cast(),
            (&mut b_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut m_u32 as *mut u32).cast(),
            (&mut k_u32 as *mut u32).cast(),
            (&mut n_u32 as *mut u32).cast(),
            (&mut g_u32 as *mut u32).cast(),
            (&mut has_zeros as *mut i32).cast(),
            (&mut has_bias as *mut i32).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_int4_linear` signature in `HIP_QUANT_SRC`; buffers were
        // verified for pool ownership and byte capacity above.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_int4_linear",
                HIP_QUANT_SRC,
                &[],
                [grid_x, grid_y, 1],
                [TILE_2D, TILE_2D, 1],
                0,
                &mut args,
            )
        }
    }

    /// Launches `fire_hip_nf4_linear` (`[m, k] @ W_nf4[n, k]^T + bias -> [m, n]`, single-level f32 absmax).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_nf4_linear(
        &self,
        x: &RocmBuffer,
        w_packed: &RocmBuffer,
        absmax: &RocmBuffer,
        bias: Option<&RocmBuffer>,
        out: &mut RocmBuffer,
        m: usize,
        k: usize,
        n: usize,
        group_size: usize,
        dtype: DType,
    ) -> FireResult<HsacoCacheHit> {
        const OP: &str = "RocmContext::launch_nf4_linear";
        let mut dtype_code = rocm_float_dtype_code(dtype)?;
        let elem_bytes = dtype.byte_size();
        if group_size == 0 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: group_size must be > 0"
            )));
        }
        require_pool(self, x, OP, "x")?;
        require_pool(self, w_packed, OP, "w_packed")?;
        require_pool(self, absmax, OP, "absmax")?;
        require_pool(self, out, OP, "out")?;

        let packed_k = k.div_ceil(2);
        let groups_per_row = k.div_ceil(group_size);
        let x_elems = m
            .checked_mul(k)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: m*k overflows usize")))?;
        let w_bytes = n.checked_mul(packed_k).ok_or_else(|| {
            FireError::InvalidArgument(format!("{OP}: n*packed_k overflows usize"))
        })?;
        let g_elems = n.checked_mul(groups_per_row).ok_or_else(|| {
            FireError::InvalidArgument(format!("{OP}: n*groups_per_row overflows usize"))
        })?;
        let out_elems = m
            .checked_mul(n)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: m*n overflows usize")))?;

        require_elem_capacity(x, 0, x_elems, elem_bytes, OP, "x")?;
        require_elem_capacity(w_packed, 0, w_bytes, 1, OP, "w_packed")?;
        require_elem_capacity(absmax, 0, g_elems, 4, OP, "absmax")?;
        require_elem_capacity(out, 0, out_elems, elem_bytes, OP, "out")?;

        let (mut b_ptr, mut has_bias): (HipDevicePtr, i32) = if let Some(b) = bias {
            require_pool(self, b, OP, "bias")?;
            require_elem_capacity(b, 0, n, elem_bytes, OP, "bias")?;
            (b.device_ptr(), 1)
        } else {
            (ptr::null_mut(), 0)
        };

        if m == 0 || n == 0 {
            return Ok(HsacoCacheHit::Memory);
        }

        let mut x_ptr = x.device_ptr();
        let mut w_ptr = w_packed.device_ptr();
        let mut abs_ptr = absmax.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut m_u32 = checked_u32(m, OP, "m")?;
        let mut k_u32 = checked_u32(k, OP, "k")?;
        let mut n_u32 = checked_u32(n, OP, "n")?;
        let mut g_u32 = checked_u32(group_size, OP, "group_size")?;
        let grid_x = checked_grid_tile(n_u32, OP)?;
        let grid_y = checked_grid_tile(m_u32, OP)?;

        let mut args: [*mut c_void; 11] = [
            (&mut x_ptr as *mut HipDevicePtr).cast(),
            (&mut w_ptr as *mut HipDevicePtr).cast(),
            (&mut abs_ptr as *mut HipDevicePtr).cast(),
            (&mut b_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut m_u32 as *mut u32).cast(),
            (&mut k_u32 as *mut u32).cast(),
            (&mut n_u32 as *mut u32).cast(),
            (&mut g_u32 as *mut u32).cast(),
            (&mut has_bias as *mut i32).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_nf4_linear` signature in `HIP_QUANT_SRC`; buffers were
        // verified for pool ownership and byte capacity above.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_nf4_linear",
                HIP_QUANT_SRC,
                &[],
                [grid_x, grid_y, 1],
                [TILE_2D, TILE_2D, 1],
                0,
                &mut args,
            )
        }
    }

    /// Launches `fire_hip_fake_quantize_per_tensor` on dense zero-offset `x[0..n] -> out[0..n]`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_fake_quantize_per_tensor(
        &self,
        x: &RocmBuffer,
        out: &mut RocmBuffer,
        n: usize,
        scale: f32,
        zero_point: i32,
        quant_min: i32,
        quant_max: i32,
        dtype: DType,
    ) -> FireResult<HsacoCacheHit> {
        const OP: &str = "RocmContext::launch_fake_quantize_per_tensor";
        let mut dtype_code = rocm_float_dtype_code(dtype)?;
        let elem_bytes = dtype.byte_size();
        if !scale.is_finite() || scale <= 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: scale must be finite and > 0 (got {scale})"
            )));
        }
        if quant_min > quant_max {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: quant_min ({quant_min}) must be <= quant_max ({quant_max})"
            )));
        }
        require_pool(self, x, OP, "x")?;
        require_pool(self, out, OP, "out")?;
        require_elem_capacity(x, 0, n, elem_bytes, OP, "x")?;
        require_elem_capacity(out, 0, n, elem_bytes, OP, "out")?;
        if n == 0 {
            return Ok(HsacoCacheHit::Memory);
        }

        let mut x_ptr = x.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut n_u64 = checked_u64(n, OP, "n")?;
        let mut scale_v = scale;
        let mut zp_v = zero_point;
        let mut qmin_v = quant_min;
        let mut qmax_v = quant_max;
        let grid_x = checked_grid_1d(n, OP)?;

        let mut args: [*mut c_void; 8] = [
            (&mut x_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut n_u64 as *mut u64).cast(),
            (&mut scale_v as *mut f32).cast(),
            (&mut zp_v as *mut i32).cast(),
            (&mut qmin_v as *mut i32).cast(),
            (&mut qmax_v as *mut i32).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_fake_quantize_per_tensor` signature in `HIP_QUANT_SRC`;
        // buffers were verified for pool ownership and byte capacity above.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_fake_quantize_per_tensor",
                HIP_QUANT_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )
        }
    }

    /// Launches `fire_hip_cdist_fwd` over dense zero-offset `[batch, p_len, feat_dim]` and `[batch, r_len, feat_dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_cdist(
        &self,
        x1: &RocmBuffer,
        x2: &RocmBuffer,
        out: &mut RocmBuffer,
        batch: usize,
        p_len: usize,
        r_len: usize,
        feat_dim: usize,
        p_norm: f32,
        dtype: DType,
    ) -> FireResult<HsacoCacheHit> {
        const OP: &str = "RocmContext::launch_cdist";
        let mut dtype_code = rocm_float_dtype_code(dtype)?;
        let elem_bytes = dtype.byte_size();
        if p_norm.is_nan() || p_norm < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: p must be >= 0 or +inf (got {p_norm})"
            )));
        }
        require_pool(self, x1, OP, "x1")?;
        require_pool(self, x2, OP, "x2")?;
        require_pool(self, out, OP, "out")?;

        let x1_elems = batch
            .checked_mul(p_len)
            .and_then(|v| v.checked_mul(feat_dim))
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: x1 dims overflow usize")))?;
        let x2_elems = batch
            .checked_mul(r_len)
            .and_then(|v| v.checked_mul(feat_dim))
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: x2 dims overflow usize")))?;
        let out_elems = batch
            .checked_mul(p_len)
            .and_then(|v| v.checked_mul(r_len))
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: out dims overflow usize")))?;

        require_elem_capacity(x1, 0, x1_elems, elem_bytes, OP, "x1")?;
        require_elem_capacity(x2, 0, x2_elems, elem_bytes, OP, "x2")?;
        require_elem_capacity(out, 0, out_elems, elem_bytes, OP, "out")?;

        if out_elems == 0 {
            return Ok(HsacoCacheHit::Memory);
        }

        let mut x1_ptr = x1.device_ptr();
        let mut x2_ptr = x2.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut batch_u32 = checked_u32(batch, OP, "batch")?;
        let mut p_u32 = checked_u32(p_len, OP, "p_len")?;
        let mut r_u32 = checked_u32(r_len, OP, "r_len")?;
        let mut d_u32 = checked_u32(feat_dim, OP, "feat_dim")?;
        let mut p_val = p_norm;
        let grid_x = checked_grid_1d(out_elems, OP)?;

        let mut args: [*mut c_void; 9] = [
            (&mut x1_ptr as *mut HipDevicePtr).cast(),
            (&mut x2_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut batch_u32 as *mut u32).cast(),
            (&mut p_u32 as *mut u32).cast(),
            (&mut r_u32 as *mut u32).cast(),
            (&mut d_u32 as *mut u32).cast(),
            (&mut p_val as *mut f32).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_cdist_fwd` signature in `HIP_TENSOR_OPS_SRC`; buffers
        // were verified for pool ownership and byte capacity above.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_cdist_fwd",
                HIP_TENSOR_OPS_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )
        }
    }

    /// Launches `fire_hip_special_unary` on dense zero-offset `x[0..n] -> out[0..n]`.
    pub fn launch_special_unary(
        &self,
        x: &RocmBuffer,
        out: &mut RocmBuffer,
        n: usize,
        op: RocmSpecialUnaryOp,
        dtype: DType,
    ) -> FireResult<HsacoCacheHit> {
        const OP: &str = "RocmContext::launch_special_unary";
        let mut dtype_code = rocm_float_dtype_code(dtype)?;
        let elem_bytes = dtype.byte_size();
        require_pool(self, x, OP, "x")?;
        require_pool(self, out, OP, "out")?;
        require_elem_capacity(x, 0, n, elem_bytes, OP, "x")?;
        require_elem_capacity(out, 0, n, elem_bytes, OP, "out")?;
        if n == 0 {
            return Ok(HsacoCacheHit::Memory);
        }

        let mut x_ptr = x.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut n_u64 = checked_u64(n, OP, "n")?;
        let mut op_code = op as u32;
        let grid_x = checked_grid_1d(n, OP)?;

        let mut args: [*mut c_void; 5] = [
            (&mut x_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut n_u64 as *mut u64).cast(),
            (&mut op_code as *mut u32).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_special_unary` signature in
        // `HIP_SPECIAL_BITWISE_MASKED_SRC`; buffers were verified for pool ownership and capacity.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_special_unary",
                HIP_SPECIAL_BITWISE_MASKED_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )
        }
    }

    /// Launches `fire_hip_special_binary` on dense zero-offset `a[0..n] op b[0..n] -> out[0..n]`.
    pub fn launch_special_binary(
        &self,
        a: &RocmBuffer,
        b: &RocmBuffer,
        out: &mut RocmBuffer,
        n: usize,
        op: RocmSpecialBinaryOp,
        dtype: DType,
    ) -> FireResult<HsacoCacheHit> {
        const OP: &str = "RocmContext::launch_special_binary";
        let mut dtype_code = rocm_float_dtype_code(dtype)?;
        let elem_bytes = dtype.byte_size();
        require_pool(self, a, OP, "a")?;
        require_pool(self, b, OP, "b")?;
        require_pool(self, out, OP, "out")?;
        require_elem_capacity(a, 0, n, elem_bytes, OP, "a")?;
        require_elem_capacity(b, 0, n, elem_bytes, OP, "b")?;
        require_elem_capacity(out, 0, n, elem_bytes, OP, "out")?;
        if n == 0 {
            return Ok(HsacoCacheHit::Memory);
        }

        let mut a_ptr = a.device_ptr();
        let mut b_ptr = b.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut n_u64 = checked_u64(n, OP, "n")?;
        let mut op_code = op as u32;
        let grid_x = checked_grid_1d(n, OP)?;

        let mut args: [*mut c_void; 6] = [
            (&mut a_ptr as *mut HipDevicePtr).cast(),
            (&mut b_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut n_u64 as *mut u64).cast(),
            (&mut op_code as *mut u32).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_special_binary` signature in
        // `HIP_SPECIAL_BITWISE_MASKED_SRC`; buffers were verified for pool ownership and capacity.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_special_binary",
                HIP_SPECIAL_BITWISE_MASKED_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )
        }
    }

    /// Launches `fire_hip_bitwise_int` (`I64`) or `fire_hip_int_bitwise17_kernel`
    /// (`I8`/`U8`/`I16`/`U16`/`I32`/`U32`/`U64`/`Bool`) on dense zero-offset buffers (`b` optional for `Not`).
    pub fn launch_bitwise_int(
        &self,
        a: &RocmBuffer,
        b: Option<&RocmBuffer>,
        out: &mut RocmBuffer,
        n: usize,
        op: RocmBitwiseOp,
        dtype: DType,
    ) -> FireResult<HsacoCacheHit> {
        const OP: &str = "RocmContext::launch_bitwise_int";
        if !(dtype.is_integer() || dtype == DType::Bool) {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: bitwise ops require integer or Bool dtype (got {dtype})"
            )));
        }
        if dtype == DType::Bool
            && matches!(
                op,
                RocmBitwiseOp::LeftShift
                    | RocmBitwiseOp::RightShift
                    | RocmBitwiseOp::LogicalRightShift
            )
        {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: Bool does not support bitwise shift {op:?}"
            )));
        }
        let elem_bytes = dtype.byte_size();
        require_pool(self, a, OP, "a")?;
        require_pool(self, out, OP, "out")?;
        require_elem_capacity(a, 0, n, elem_bytes, OP, "a")?;
        require_elem_capacity(out, 0, n, elem_bytes, OP, "out")?;

        let mut b_ptr: HipDevicePtr = if op == RocmBitwiseOp::Not {
            if let Some(bb) = b {
                require_pool(self, bb, OP, "b")?;
                bb.device_ptr()
            } else {
                ptr::null_mut()
            }
        } else {
            let bb = b.ok_or_else(|| {
                FireError::InvalidArgument(format!("{OP}: binary bitwise op {op:?} requires rhs"))
            })?;
            require_pool(self, bb, OP, "b")?;
            require_elem_capacity(bb, 0, n, elem_bytes, OP, "b")?;
            bb.device_ptr()
        };

        if n == 0 {
            return Ok(HsacoCacheHit::Memory);
        }

        let mut a_ptr = a.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut n_u64 = checked_u64(n, OP, "n")?;
        let mut op_code = op as u32;
        let grid_x = checked_grid_1d(n, OP)?;

        if dtype == DType::I64 {
            let mut args: [*mut c_void; 5] = [
                (&mut a_ptr as *mut HipDevicePtr).cast(),
                (&mut b_ptr as *mut HipDevicePtr).cast(),
                (&mut out_ptr as *mut HipDevicePtr).cast(),
                (&mut n_u64 as *mut u64).cast(),
                (&mut op_code as *mut u32).cast(),
            ];

            // SAFETY: `args` matches `fire_hip_bitwise_int` signature in
            // `HIP_SPECIAL_BITWISE_MASKED_SRC`; buffers were verified for pool ownership and capacity.
            return unsafe {
                self.launch_cached_kernel(
                    "fire_hip_bitwise_int",
                    HIP_SPECIAL_BITWISE_MASKED_SRC,
                    &[],
                    [grid_x, 1, 1],
                    [BLOCK_1D, 1, 1],
                    0,
                    &mut args,
                )
            };
        }

        let mut a_off_u64: u64 = 0;
        let mut b_off_u64: u64 = 0;
        let mut dt_code = wave13_dtype17_code(dtype);
        let mut args: [*mut c_void; 8] = [
            (&mut a_ptr as *mut HipDevicePtr).cast(),
            (&mut b_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut a_off_u64 as *mut u64).cast(),
            (&mut b_off_u64 as *mut u64).cast(),
            (&mut n_u64 as *mut u64).cast(),
            (&mut op_code as *mut u32).cast(),
            (&mut dt_code as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_int_bitwise17_kernel` in `HIP_WAVE13_DTYPE17_OPS_SRC`;
        // buffers were verified for pool ownership and byte capacity above.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_int_bitwise17_kernel",
                HIP_WAVE13_DTYPE17_OPS_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )
        }
    }

    /// Launches `fire_hip_searchsorted` writing `I32` insertion indices over `[batch, num_values]`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_searchsorted(
        &self,
        sorted_seq: &RocmBuffer,
        values: &RocmBuffer,
        out: &mut RocmBuffer,
        batch: usize,
        seq_len: usize,
        num_values: usize,
        seq_is_1d: bool,
        right_mode: bool,
        dtype: DType,
    ) -> FireResult<HsacoCacheHit> {
        const OP: &str = "RocmContext::launch_searchsorted";
        let mut dtype_code = rocm_float_dtype_code(dtype)?;
        let elem_bytes = dtype.byte_size();
        require_pool(self, sorted_seq, OP, "sorted_seq")?;
        require_pool(self, values, OP, "values")?;
        require_pool(self, out, OP, "out")?;

        let seq_rows = if seq_is_1d { 1 } else { batch };
        let seq_elems = seq_rows
            .checked_mul(seq_len)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: seq dims overflow usize")))?;
        let val_elems = batch.checked_mul(num_values).ok_or_else(|| {
            FireError::InvalidArgument(format!("{OP}: value dims overflow usize"))
        })?;

        require_elem_capacity(sorted_seq, 0, seq_elems, elem_bytes, OP, "sorted_seq")?;
        require_elem_capacity(values, 0, val_elems, elem_bytes, OP, "values")?;
        require_elem_capacity(out, 0, val_elems, 4, OP, "out")?;

        if val_elems == 0 {
            return Ok(HsacoCacheHit::Memory);
        }

        let mut seq_ptr = sorted_seq.device_ptr();
        let mut val_ptr = values.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut batch_u64 = checked_u64(batch, OP, "batch")?;
        let mut seq_len_u64 = checked_u64(seq_len, OP, "seq_len")?;
        let mut num_val_u64 = checked_u64(num_values, OP, "num_values")?;
        let mut seq_1d_i32 = i32::from(seq_is_1d);
        let mut right_i32 = i32::from(right_mode);
        let grid_x = checked_grid_1d(val_elems, OP)?;

        let mut args: [*mut c_void; 9] = [
            (&mut seq_ptr as *mut HipDevicePtr).cast(),
            (&mut val_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut batch_u64 as *mut u64).cast(),
            (&mut seq_len_u64 as *mut u64).cast(),
            (&mut num_val_u64 as *mut u64).cast(),
            (&mut seq_1d_i32 as *mut i32).cast(),
            (&mut right_i32 as *mut i32).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_searchsorted` signature in `HIP_TENSOR_OPS_SRC`;
        // buffers were verified for pool ownership and byte capacity above.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_searchsorted",
                HIP_TENSOR_OPS_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )
        }
    }

    /// Launches `fire_hip_masked_reduce` reducing `[outer, axis, inner] -> [outer, inner]` with a
    /// `Bool`/`U8` byte mask.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_masked_reduce(
        &self,
        x: &RocmBuffer,
        mask: &RocmBuffer,
        out: &mut RocmBuffer,
        outer: usize,
        axis: usize,
        inner: usize,
        op: RocmMaskedReduceOp,
        dtype: DType,
    ) -> FireResult<HsacoCacheHit> {
        const OP: &str = "RocmContext::launch_masked_reduce";
        let mut dtype_code = rocm_float_dtype_code(dtype)?;
        let elem_bytes = dtype.byte_size();
        require_pool(self, x, OP, "x")?;
        require_pool(self, mask, OP, "mask")?;
        require_pool(self, out, OP, "out")?;

        let slices = outer
            .checked_mul(inner)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: slices overflow usize")))?;
        let in_elems = slices.checked_mul(axis).ok_or_else(|| {
            FireError::InvalidArgument(format!("{OP}: input dims overflow usize"))
        })?;
        require_elem_capacity(x, 0, in_elems, elem_bytes, OP, "x")?;
        require_elem_capacity(mask, 0, in_elems, 1, OP, "mask")?;
        require_elem_capacity(out, 0, slices, elem_bytes, OP, "out")?;

        if slices == 0 {
            return Ok(HsacoCacheHit::Memory);
        }

        let mut x_ptr = x.device_ptr();
        let mut m_ptr = mask.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut outer_u64 = checked_u64(outer, OP, "outer")?;
        let mut axis_u64 = checked_u64(axis, OP, "axis")?;
        let mut inner_u64 = checked_u64(inner, OP, "inner")?;
        let mut op_code = op as u32;
        let grid_x = checked_grid_1d(slices, OP)?;

        let mut args: [*mut c_void; 8] = [
            (&mut x_ptr as *mut HipDevicePtr).cast(),
            (&mut m_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut outer_u64 as *mut u64).cast(),
            (&mut axis_u64 as *mut u64).cast(),
            (&mut inner_u64 as *mut u64).cast(),
            (&mut op_code as *mut u32).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_masked_reduce` signature in
        // `HIP_SPECIAL_BITWISE_MASKED_SRC`; buffers were verified for pool ownership and capacity.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_masked_reduce",
                HIP_SPECIAL_BITWISE_MASKED_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )
        }
    }

    /// Native 17x17 dtype cast (`DType::ALL x DType::ALL`) on ROCm supporting contiguous and
    /// arbitrarily strided views with zero CPU fallback.
    pub fn run_cast_dtype(&self, x: TensorView<'_>, dst_dtype: DType) -> FireResult<RocmBuffer> {
        const OP: &str = "RocmContext::run_cast_dtype";
        if x.dtype == dst_dtype {
            return self.run_contiguous_copy(x);
        }
        let src_buf = validate_rocm_view_bounds(self, &x, OP, "x")?;
        let numel = x.shape.checked_numel()?;
        let out_bytes = numel.checked_mul(dst_dtype.byte_size()).ok_or_else(|| {
            FireError::InvalidArgument(format!("{OP}: output byte size overflows usize"))
        })?;
        let out = self.alloc_zeroed(out_bytes)?;
        if numel == 0 {
            return Ok(out);
        }

        let is_contig = x.is_contiguous();
        let rank = x.shape.rank();
        let meta_buf = if is_contig {
            self.alloc_zeroed(0)?
        } else {
            let mut meta_bytes = Vec::with_capacity(rank * 16);
            for &d in x.shape.dims() {
                meta_bytes.extend_from_slice(&checked_u64(d, OP, "dim")?.to_le_bytes());
            }
            for &s in x.strides.as_slice() {
                meta_bytes.extend_from_slice(&checked_u64(s, OP, "stride")?.to_le_bytes());
            }
            self.alloc_from_bytes(&meta_bytes)?
        };

        let mut src_ptr = src_buf.device_ptr();
        let mut dst_ptr = out.device_ptr();
        let mut meta_ptr = meta_buf.device_ptr();
        let mut src_off = checked_u64(x.offset, OP, "x_offset")?;
        let mut n_u64 = checked_u64(numel, OP, "n")?;
        let mut rank_u32 = checked_u32(rank, OP, "rank")?;
        let mut contig_i32 = i32::from(is_contig);
        let mut src_dt = wave13_dtype17_code(x.dtype);
        let mut dst_dt = wave13_dtype17_code(dst_dtype);
        let grid_x = checked_grid_1d(numel, OP)?;

        let mut args: [*mut c_void; 9] = [
            (&mut src_ptr as *mut HipDevicePtr).cast(),
            (&mut dst_ptr as *mut HipDevicePtr).cast(),
            (&mut meta_ptr as *mut HipDevicePtr).cast(),
            (&mut src_off as *mut u64).cast(),
            (&mut n_u64 as *mut u64).cast(),
            (&mut rank_u32 as *mut u32).cast(),
            (&mut contig_i32 as *mut i32).cast(),
            (&mut src_dt as *mut i32).cast(),
            (&mut dst_dt as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_cast_dtype17_kernel` in `HIP_WAVE13_DTYPE17_OPS_SRC`;
        // all device buffers belong to `self.pool` and were bounds-verified above.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_cast_dtype17_kernel",
                HIP_WAVE13_DTYPE17_OPS_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        Ok(out)
    }

    /// Native 17-dtype N-D contiguous copy materializing any strided or offset ROCm view on-device
    /// with zero CPU fallback.
    pub fn run_contiguous_copy(&self, x: TensorView<'_>) -> FireResult<RocmBuffer> {
        const OP: &str = "RocmContext::run_contiguous_copy";
        let src_buf = validate_rocm_view_bounds(self, &x, OP, "x")?;
        let numel = x.shape.checked_numel()?;
        let elem_bytes = x.dtype.byte_size();
        let out_bytes = numel.checked_mul(elem_bytes).ok_or_else(|| {
            FireError::InvalidArgument(format!("{OP}: output byte size overflows usize"))
        })?;
        let mut out = self.alloc_zeroed(out_bytes)?;
        if numel == 0 {
            return Ok(out);
        }
        if x.is_dense_zero_offset() && src_buf.len() == out_bytes {
            self.copy_device_to_device(&mut out, src_buf)?;
            return Ok(out);
        }

        let rank = x.shape.rank();
        let mut meta_bytes = Vec::with_capacity(rank * 16);
        for &d in x.shape.dims() {
            meta_bytes.extend_from_slice(&checked_u64(d, OP, "dim")?.to_le_bytes());
        }
        for &s in x.strides.as_slice() {
            meta_bytes.extend_from_slice(&checked_u64(s, OP, "stride")?.to_le_bytes());
        }
        let meta_buf = self.alloc_from_bytes(&meta_bytes)?;

        let mut src_ptr = src_buf.device_ptr();
        let mut dst_ptr = out.device_ptr();
        let mut meta_ptr = meta_buf.device_ptr();
        let mut src_off = checked_u64(x.offset, OP, "x_offset")?;
        let mut n_u64 = checked_u64(numel, OP, "n")?;
        let mut rank_u32 = checked_u32(rank, OP, "rank")?;
        let mut elem_b_u32 = checked_u32(elem_bytes, OP, "elem_bytes")?;
        let grid_x = checked_grid_1d(numel, OP)?;

        let mut args: [*mut c_void; 7] = [
            (&mut src_ptr as *mut HipDevicePtr).cast(),
            (&mut dst_ptr as *mut HipDevicePtr).cast(),
            (&mut meta_ptr as *mut HipDevicePtr).cast(),
            (&mut src_off as *mut u64).cast(),
            (&mut n_u64 as *mut u64).cast(),
            (&mut rank_u32 as *mut u32).cast(),
            (&mut elem_b_u32 as *mut u32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_contiguous_copy17_kernel` in `HIP_WAVE13_DTYPE17_OPS_SRC`;
        // all device buffers belong to `self.pool` and were bounds-verified above.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_contiguous_copy17_kernel",
                HIP_WAVE13_DTYPE17_OPS_SRC,
                &[],
                [grid_x, 1, 1],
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
    ) -> FireResult<RocmBuffer> {
        const OP: &str = "RocmContext::run_int_compare";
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
        let a_orig = validate_rocm_view_bounds(self, &a, OP, "a")?;
        let b_orig = validate_rocm_view_bounds(self, &b, OP, "b")?;
        let a_owned = (!a.is_contiguous())
            .then(|| self.run_contiguous_copy(a))
            .transpose()?;
        let b_owned = (!b.is_contiguous())
            .then(|| self.run_contiguous_copy(b))
            .transpose()?;
        let (a_buf, a_off_sz) = match a_owned.as_ref() {
            Some(buf) => (buf, 0usize),
            None => (a_orig, a.offset),
        };
        let (b_buf, b_off_sz) = match b_owned.as_ref() {
            Some(buf) => (buf, 0usize),
            None => (b_orig, b.offset),
        };
        let n = a.shape.checked_numel()?;
        let out = self.alloc_zeroed(n)?;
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
        let mut dt_code = wave13_dtype17_code(a.dtype);
        let grid_x = checked_grid_1d(n, OP)?;

        let mut args: [*mut c_void; 8] = [
            (&mut a_ptr as *mut HipDevicePtr).cast(),
            (&mut b_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut a_off as *mut u64).cast(),
            (&mut b_off as *mut u64).cast(),
            (&mut n_u64 as *mut u64).cast(),
            (&mut cmp as *mut u32).cast(),
            (&mut dt_code as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_int_compare17_kernel` in `HIP_WAVE13_DTYPE17_OPS_SRC`;
        // all device buffers belong to `self.pool` and were bounds-verified above.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_int_compare17_kernel",
                HIP_WAVE13_DTYPE17_OPS_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        Ok(out)
    }

    /// Native integer axis reduction (`0=Sum, 1=Prod, 2=Max, 3=Min`) across all signed/unsigned
    /// integer dtypes (`I8`, `U8`, `I16`, `U16`, `I32`, `U32`, `I64`, `U64`) with configurable
    /// integer output dtype (e.g. `I16 -> I64` sum/prod promotion or `I16 -> I16` max/min).
    pub fn run_int_reduce17(
        &self,
        x: TensorView<'_>,
        dim: usize,
        op_code: u32,
        out_dtype: DType,
    ) -> FireResult<RocmBuffer> {
        const OP: &str = "RocmContext::run_int_reduce17";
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
        let x_orig = validate_rocm_view_bounds(self, &x, OP, "x")?;
        let x_owned = (!x.is_contiguous())
            .then(|| self.run_contiguous_copy(x))
            .transpose()?;
        let (x_buf, x_off_sz) = match x_owned.as_ref() {
            Some(buf) => (buf, 0usize),
            None => (x_orig, x.offset),
        };
        let slices = outer
            .checked_mul(inner)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: slices overflow")))?;
        let out_bytes = slices.checked_mul(out_dtype.byte_size()).ok_or_else(|| {
            FireError::InvalidArgument(format!("{OP}: output byte size overflow"))
        })?;
        let out = self.alloc_zeroed(out_bytes)?;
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
        let mut in_dt = wave13_dtype17_code(x.dtype);
        let mut out_dt = wave13_dtype17_code(out_dtype);
        let grid_x = checked_grid_1d(slices, OP)?;

        let mut args: [*mut c_void; 9] = [
            (&mut x_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut x_off as *mut u64).cast(),
            (&mut outer_u64 as *mut u64).cast(),
            (&mut axis_u64 as *mut u64).cast(),
            (&mut inner_u64 as *mut u64).cast(),
            (&mut op_u32 as *mut u32).cast(),
            (&mut in_dt as *mut i32).cast(),
            (&mut out_dt as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_int_reduce17_kernel` in `HIP_WAVE13_DTYPE17_OPS_SRC`;
        // all device buffers belong to `self.pool` and were bounds-verified above.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_int_reduce17_kernel",
                HIP_WAVE13_DTYPE17_OPS_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        Ok(out)
    }

    /// Native 17-dtype `where(cond, a, b)` selection on ROCm with zero CPU fallback.
    pub fn run_where17(
        &self,
        cond: TensorView<'_>,
        a: TensorView<'_>,
        b: TensorView<'_>,
    ) -> FireResult<RocmBuffer> {
        const OP: &str = "RocmContext::run_where17";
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
        let c_orig = validate_rocm_view_bounds(self, &cond, OP, "cond")?;
        let a_orig = validate_rocm_view_bounds(self, &a, OP, "a")?;
        let b_orig = validate_rocm_view_bounds(self, &b, OP, "b")?;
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
            None => (c_orig, cond.offset),
        };
        let (a_buf, a_off_sz) = match a_owned.as_ref() {
            Some(buf) => (buf, 0usize),
            None => (a_orig, a.offset),
        };
        let (b_buf, b_off_sz) = match b_owned.as_ref() {
            Some(buf) => (buf, 0usize),
            None => (b_orig, b.offset),
        };
        let n = a.shape.checked_numel()?;
        let elem_bytes = a.dtype.byte_size();
        let out_bytes = n.checked_mul(elem_bytes).ok_or_else(|| {
            FireError::InvalidArgument(format!("{OP}: output byte size overflow"))
        })?;
        let out = self.alloc_zeroed(out_bytes)?;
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
        let grid_x = checked_grid_1d(n, OP)?;

        let mut args: [*mut c_void; 9] = [
            (&mut c_ptr as *mut HipDevicePtr).cast(),
            (&mut a_ptr as *mut HipDevicePtr).cast(),
            (&mut b_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut c_off as *mut u64).cast(),
            (&mut a_off as *mut u64).cast(),
            (&mut b_off as *mut u64).cast(),
            (&mut n_u64 as *mut u64).cast(),
            (&mut eb_u32 as *mut u32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_where17_kernel` in `HIP_WAVE13_DTYPE17_OPS_SRC`;
        // all device buffers belong to `self.pool` and were bounds-verified above.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_where17_kernel",
                HIP_WAVE13_DTYPE17_OPS_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        Ok(out)
    }

    /// Native 17-dtype bounds-checked `gather(x, dim, index)` on ROCm supporting `I32`/`I64` indices.
    pub fn run_gather17(
        &self,
        x: TensorView<'_>,
        dim: usize,
        index: TensorView<'_>,
    ) -> FireResult<RocmBuffer> {
        const OP: &str = "RocmContext::run_gather17";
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

        let x_orig = validate_rocm_view_bounds(self, &x, OP, "x")?;
        let i_orig = validate_rocm_view_bounds(self, &index, OP, "index")?;
        let x_owned = (!x.is_contiguous())
            .then(|| self.run_contiguous_copy(x))
            .transpose()?;
        let i_owned = (!index.is_contiguous())
            .then(|| self.run_contiguous_copy(index))
            .transpose()?;
        let (x_buf, x_off_sz) = match x_owned.as_ref() {
            Some(buf) => (buf, 0usize),
            None => (x_orig, x.offset),
        };
        let (i_buf, i_off_sz) = match i_owned.as_ref() {
            Some(buf) => (buf, 0usize),
            None => (i_orig, index.offset),
        };

        let total = index.shape.checked_numel()?;
        let elem_bytes = x.dtype.byte_size();
        let out_bytes = total.checked_mul(elem_bytes).ok_or_else(|| {
            FireError::InvalidArgument(format!("{OP}: output byte size overflow"))
        })?;
        let out = self.alloc_zeroed(out_bytes)?;
        if total == 0 {
            return Ok(out);
        }

        let err_flag = self.alloc_zeroed(4)?;
        let mut x_ptr = x_buf.device_ptr();
        let mut i_ptr = i_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut err_ptr = err_flag.device_ptr();
        let mut x_off = checked_u64(x_off_sz, OP, "x_offset")?;
        let mut i_off = checked_u64(i_off_sz, OP, "idx_offset")?;
        let mut outer_u64 = checked_u64(outer, OP, "outer")?;
        let mut src_dim_u64 = checked_u64(src_dim, OP, "src_dim")?;
        let mut idx_dim_u64 = checked_u64(idx_dim, OP, "idx_dim")?;
        let mut inner_u64 = checked_u64(inner, OP, "inner")?;
        let mut eb_u32 = checked_u32(elem_bytes, OP, "elem_bytes")?;
        let grid_x = checked_grid_1d(total, OP)?;

        let mut args: [*mut c_void; 12] = [
            (&mut x_ptr as *mut HipDevicePtr).cast(),
            (&mut i_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut err_ptr as *mut HipDevicePtr).cast(),
            (&mut x_off as *mut u64).cast(),
            (&mut i_off as *mut u64).cast(),
            (&mut outer_u64 as *mut u64).cast(),
            (&mut src_dim_u64 as *mut u64).cast(),
            (&mut idx_dim_u64 as *mut u64).cast(),
            (&mut inner_u64 as *mut u64).cast(),
            (&mut idx_is_i64 as *mut i32).cast(),
            (&mut eb_u32 as *mut u32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_gather17_kernel` in `HIP_WAVE13_DTYPE17_OPS_SRC`;
        // all device buffers belong to `self.pool` and were bounds-verified above.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_gather17_kernel",
                HIP_WAVE13_DTYPE17_OPS_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        let flag_bytes = err_flag.read_to_host_bytes()?;
        if flag_bytes.len() >= 4
            && u32::from_le_bytes([flag_bytes[0], flag_bytes[1], flag_bytes[2], flag_bytes[3]]) != 0
        {
            return Err(FireError::OutOfBounds(format!(
                "{OP}: gather index out of bounds for dim {dim} size {src_dim}"
            )));
        }
        Ok(out)
    }
}
