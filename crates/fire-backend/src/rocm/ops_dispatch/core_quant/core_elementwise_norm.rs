//! Core elementwise, tiled GEMM, softmax, normalization, and axis-reduction HIP launchers on
//! [`RocmContext`].

use std::ffi::c_void;
use std::ptr;

use fire_types::{DType, FireError, FireResult};

use super::super::{
    checked_grid_1d, checked_grid_tile, checked_u32, checked_u64, require_elem_capacity,
    require_pool, BLOCK_1D, TILE_2D,
};
use crate::rocm::driver::HipDevicePtr;
use crate::rocm::hiprtc::HsacoCacheHit;
use crate::rocm::kernels::{
    rocm_binary_op_code, rocm_float_dtype_code, rocm_reduce_op_code, rocm_unary_op_code,
    HIP_BINARY_SRC, HIP_MATMUL_SRC, HIP_NORM_EXT_SRC, HIP_REDUCE_SRC, HIP_RMS_NORM_SRC,
    HIP_SOFTMAX_SRC, HIP_UNARY_SRC,
};
use crate::rocm::kernels_moe_dtype17::{wave13_dtype17_code, HIP_WAVE13_DTYPE17_OPS_SRC};
use crate::rocm::pool::RocmBuffer;
use crate::rocm::RocmContext;
use crate::{BinaryOp, ReduceOp, UnaryOp};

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
}
