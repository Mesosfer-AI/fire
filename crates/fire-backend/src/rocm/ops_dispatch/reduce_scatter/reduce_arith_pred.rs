//! ROCm runtime dispatch for logsumexp, amax/amin, nan-reductions, prod,
//! fused addcmul/addcdiv, and unary predicates.

use std::ffi::c_void;
use std::ptr;

use fire_types::{DType, FireError, FireResult, Shape, Strides};

use super::super::reduce_sim as mock_sim;
use super::super::{
    checked_bytes, checked_grid_1d, checked_u32, checked_u64, ensure_contiguous_rocm, is_mock_rocm,
    pack_u64_slice_bytes, require_rocm_view, validate_dim_and_layout, BLOCK_1D,
};
use crate::rocm::driver::HipDevicePtr;
use crate::rocm::kernels::rocm_float_dtype_code;
use crate::rocm::kernels_reduce_scatter::{
    HIP_WAVE12_AMAX_AMIN_BWD_SRC, HIP_WAVE12_AMAX_AMIN_FWD_SRC, HIP_WAVE12_BINARY_FUSED_SRC,
    HIP_WAVE12_LOGSUMEXP_BWD_SRC, HIP_WAVE12_LOGSUMEXP_FWD_SRC, HIP_WAVE12_NAN_REDUCE_SRC,
    HIP_WAVE12_PROD_BWD_SRC, HIP_WAVE12_PROD_FWD_SRC, HIP_WAVE12_UNARY_PRED_SRC,
};
use crate::rocm::pool::RocmBuffer;
use crate::rocm::RocmContext;
use crate::{StorageBuffer, TensorView};

#[inline]
pub(super) fn is_wave13_ext_int(dtype: DType) -> bool {
    matches!(dtype, DType::I16 | DType::U16 | DType::U32 | DType::U64)
}

#[inline]
pub(super) fn wave12_scalar_dtype_code(dtype: DType) -> FireResult<i32> {
    match dtype {
        DType::F32 => Ok(0),
        DType::F16 => Ok(1),
        DType::BF16 => Ok(2),
        DType::F8E4M3Fn => Ok(3),
        DType::F8E5M2 => Ok(4),
        DType::I32 => Ok(5),
        DType::I64 => Ok(6),
        DType::I8 => Ok(7),
        DType::U8 => Ok(8),
        DType::Bool => Ok(9),
        other => Err(FireError::DTypeMismatch(format!(
            "ROCm Wave 12 kernel does not support dtype {other}"
        ))),
    }
}

impl RocmContext {
    /// 1. Launches `fire_hip_wave12_logsumexp_fwd` along `dim`.
    pub fn run_wave12_logsumexp_fwd(
        &self,
        x: TensorView<'_>,
        dim: usize,
        keepdim: bool,
    ) -> FireResult<RocmBuffer> {
        const OP: &str = "RocmContext::run_wave12_logsumexp_fwd";
        let _ = keepdim;
        let mut dtype_code = rocm_float_dtype_code(x.dtype)?;
        let (x_buf, x_off_sz) = ensure_contiguous_rocm(self, &x, OP, "x")?;
        let (outer, axis, inner) = validate_dim_and_layout(x.shape, dim, OP)?;
        let slices = outer
            .checked_mul(inner)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: slices overflow usize")))?;
        let out_bytes = checked_bytes(slices, x.dtype.byte_size(), OP)?;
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
        let grid_x = checked_grid_1d(slices, OP)?;

        let mut args: [*mut c_void; 7] = [
            (&mut x_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut x_off as *mut u64).cast(),
            (&mut outer_u64 as *mut u64).cast(),
            (&mut axis_u64 as *mut u64).cast(),
            (&mut inner_u64 as *mut u64).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_wave12_logsumexp_fwd` in `HIP_WAVE12_LOGSUMEXP_FWD_SRC`;
        // all device buffers belong to `self.pool` and were bounds-verified above.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_wave12_logsumexp_fwd",
                HIP_WAVE12_LOGSUMEXP_FWD_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_rocm(self) {
            mock_sim::sim_logsumexp_fwd(
                x_buf.as_buf(),
                &out,
                x_off_sz,
                outer,
                axis,
                inner,
                x.dtype,
            )?;
        }
        Ok(out)
    }

    /// 2. Launches `fire_hip_wave12_logsumexp_bwd` along `dim`.
    pub fn run_wave12_logsumexp_bwd(
        &self,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
        lse: TensorView<'_>,
        dim: usize,
    ) -> FireResult<RocmBuffer> {
        const OP: &str = "RocmContext::run_wave12_logsumexp_bwd";
        let mut dtype_code = rocm_float_dtype_code(x.dtype)?;
        if grad_out.dtype != x.dtype || lse.dtype != x.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: dtype mismatch (x={}, grad_out={}, lse={})",
                x.dtype, grad_out.dtype, lse.dtype
            )));
        }
        let (g_buf, g_off_sz) = ensure_contiguous_rocm(self, &grad_out, OP, "grad_out")?;
        let (x_buf, x_off_sz) = ensure_contiguous_rocm(self, &x, OP, "x")?;
        let (lse_buf, lse_off_sz) = ensure_contiguous_rocm(self, &lse, OP, "lse")?;
        let (outer, axis, inner) = validate_dim_and_layout(x.shape, dim, OP)?;
        let slices = outer
            .checked_mul(inner)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: slices overflow usize")))?;
        if grad_out.shape.checked_numel()? != slices || lse.shape.checked_numel()? != slices {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: grad_out ({}) and lse ({}) must have {slices} elements",
                grad_out.shape, lse.shape
            )));
        }
        let total = x.shape.checked_numel()?;
        let out_bytes = checked_bytes(total, x.dtype.byte_size(), OP)?;
        let grad_x = self.alloc_zeroed(out_bytes)?;
        if total == 0 {
            return Ok(grad_x);
        }

        let mut g_ptr = g_buf.device_ptr();
        let mut x_ptr = x_buf.device_ptr();
        let mut lse_ptr = lse_buf.device_ptr();
        let mut gx_ptr = grad_x.device_ptr();
        let mut g_off = checked_u64(g_off_sz, OP, "g_offset")?;
        let mut x_off = checked_u64(x_off_sz, OP, "x_offset")?;
        let mut lse_off = checked_u64(lse_off_sz, OP, "lse_offset")?;
        let mut outer_u64 = checked_u64(outer, OP, "outer")?;
        let mut axis_u64 = checked_u64(axis, OP, "axis")?;
        let mut inner_u64 = checked_u64(inner, OP, "inner")?;
        let grid_x = checked_grid_1d(total, OP)?;

        let mut args: [*mut c_void; 11] = [
            (&mut g_ptr as *mut HipDevicePtr).cast(),
            (&mut x_ptr as *mut HipDevicePtr).cast(),
            (&mut lse_ptr as *mut HipDevicePtr).cast(),
            (&mut gx_ptr as *mut HipDevicePtr).cast(),
            (&mut g_off as *mut u64).cast(),
            (&mut x_off as *mut u64).cast(),
            (&mut lse_off as *mut u64).cast(),
            (&mut outer_u64 as *mut u64).cast(),
            (&mut axis_u64 as *mut u64).cast(),
            (&mut inner_u64 as *mut u64).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_wave12_logsumexp_bwd` in `HIP_WAVE12_LOGSUMEXP_BWD_SRC`;
        // all device buffers belong to `self.pool` and were bounds-verified above.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_wave12_logsumexp_bwd",
                HIP_WAVE12_LOGSUMEXP_BWD_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_rocm(self) {
            mock_sim::sim_logsumexp_bwd(
                g_buf.as_buf(),
                x_buf.as_buf(),
                lse_buf.as_buf(),
                &grad_x,
                g_off_sz,
                x_off_sz,
                lse_off_sz,
                outer,
                axis,
                inner,
                x.dtype,
            )?;
        }
        Ok(grad_x)
    }

    /// 3. Launches `fire_hip_wave12_amax_amin_fwd` along `dim`.
    pub fn run_wave12_amax_amin_fwd(
        &self,
        x: TensorView<'_>,
        dim: usize,
        keepdim: bool,
        is_max: bool,
    ) -> FireResult<RocmBuffer> {
        const OP: &str = "RocmContext::run_wave12_amax_amin_fwd";
        let _ = keepdim;
        if is_wave13_ext_int(x.dtype) {
            return self.run_int_reduce17(x, dim, if is_max { 2 } else { 3 }, x.dtype);
        }
        let mut dtype_code = wave12_scalar_dtype_code(x.dtype)?;
        let (x_buf, x_off_sz) = ensure_contiguous_rocm(self, &x, OP, "x")?;
        let (outer, axis, inner) = validate_dim_and_layout(x.shape, dim, OP)?;
        if axis == 0 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: cannot reduce empty dimension {dim}"
            )));
        }
        let slices = outer
            .checked_mul(inner)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: slices overflow usize")))?;
        let out_bytes = checked_bytes(slices, x.dtype.byte_size(), OP)?;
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
        let mut is_max_i32 = i32::from(is_max);
        let grid_x = checked_grid_1d(slices, OP)?;

        let mut args: [*mut c_void; 8] = [
            (&mut x_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut x_off as *mut u64).cast(),
            (&mut outer_u64 as *mut u64).cast(),
            (&mut axis_u64 as *mut u64).cast(),
            (&mut inner_u64 as *mut u64).cast(),
            (&mut is_max_i32 as *mut i32).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_wave12_amax_amin_fwd` in `HIP_WAVE12_AMAX_AMIN_FWD_SRC`;
        // all device buffers belong to `self.pool` and were bounds-verified above.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_wave12_amax_amin_fwd",
                HIP_WAVE12_AMAX_AMIN_FWD_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_rocm(self) {
            mock_sim::sim_amax_amin_fwd(
                x_buf.as_buf(),
                &out,
                x_off_sz,
                outer,
                axis,
                inner,
                is_max,
                x.dtype,
            )?;
        }
        Ok(out)
    }

    /// 4. Launches `fire_hip_wave12_amax_amin_bwd` with even tie-splitting along `dim`.
    pub fn run_wave12_amax_amin_bwd(
        &self,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
        y: TensorView<'_>,
        dim: usize,
    ) -> FireResult<RocmBuffer> {
        const OP: &str = "RocmContext::run_wave12_amax_amin_bwd";
        let mut dtype_code = rocm_float_dtype_code(x.dtype)?;
        if grad_out.dtype != x.dtype || y.dtype != x.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: dtype mismatch (x={}, grad_out={}, y={})",
                x.dtype, grad_out.dtype, y.dtype
            )));
        }
        let (g_buf, g_off_sz) = ensure_contiguous_rocm(self, &grad_out, OP, "grad_out")?;
        let (x_buf, x_off_sz) = ensure_contiguous_rocm(self, &x, OP, "x")?;
        let (y_buf, y_off_sz) = ensure_contiguous_rocm(self, &y, OP, "y")?;
        let (outer, axis, inner) = validate_dim_and_layout(x.shape, dim, OP)?;
        let slices = outer
            .checked_mul(inner)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: slices overflow usize")))?;
        if grad_out.shape.checked_numel()? != slices || y.shape.checked_numel()? != slices {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: grad_out ({}) and y ({}) must have {slices} elements",
                grad_out.shape, y.shape
            )));
        }
        let total = x.shape.checked_numel()?;
        let out_bytes = checked_bytes(total, x.dtype.byte_size(), OP)?;
        let grad_x = self.alloc_zeroed(out_bytes)?;
        if total == 0 {
            return Ok(grad_x);
        }

        let mut g_ptr = g_buf.device_ptr();
        let mut x_ptr = x_buf.device_ptr();
        let mut y_ptr = y_buf.device_ptr();
        let mut gx_ptr = grad_x.device_ptr();
        let mut g_off = checked_u64(g_off_sz, OP, "g_offset")?;
        let mut x_off = checked_u64(x_off_sz, OP, "x_offset")?;
        let mut y_off = checked_u64(y_off_sz, OP, "y_offset")?;
        let mut outer_u64 = checked_u64(outer, OP, "outer")?;
        let mut axis_u64 = checked_u64(axis, OP, "axis")?;
        let mut inner_u64 = checked_u64(inner, OP, "inner")?;
        let grid_x = checked_grid_1d(slices, OP)?;

        let mut args: [*mut c_void; 11] = [
            (&mut g_ptr as *mut HipDevicePtr).cast(),
            (&mut x_ptr as *mut HipDevicePtr).cast(),
            (&mut y_ptr as *mut HipDevicePtr).cast(),
            (&mut gx_ptr as *mut HipDevicePtr).cast(),
            (&mut g_off as *mut u64).cast(),
            (&mut x_off as *mut u64).cast(),
            (&mut y_off as *mut u64).cast(),
            (&mut outer_u64 as *mut u64).cast(),
            (&mut axis_u64 as *mut u64).cast(),
            (&mut inner_u64 as *mut u64).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_wave12_amax_amin_bwd` in `HIP_WAVE12_AMAX_AMIN_BWD_SRC`;
        // all device buffers belong to `self.pool` and were bounds-verified above.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_wave12_amax_amin_bwd",
                HIP_WAVE12_AMAX_AMIN_BWD_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_rocm(self) {
            mock_sim::sim_amax_amin_bwd(
                g_buf.as_buf(),
                x_buf.as_buf(),
                y_buf.as_buf(),
                &grad_x,
                g_off_sz,
                x_off_sz,
                y_off_sz,
                outer,
                axis,
                inner,
                x.dtype,
            )?;
        }
        Ok(grad_x)
    }

    /// 5. Launches `fire_hip_wave12_nan_reduce` (`nansum` when `!is_mean`, `nanmean` when `is_mean`).
    pub fn run_wave12_nan_reduce(
        &self,
        x: TensorView<'_>,
        dim: usize,
        is_mean: bool,
    ) -> FireResult<RocmBuffer> {
        const OP: &str = "RocmContext::run_wave12_nan_reduce";
        if !is_mean && is_wave13_ext_int(x.dtype) {
            return self.run_int_reduce17(x, dim, 0, x.dtype);
        }
        let mut dtype_code = if is_mean {
            rocm_float_dtype_code(x.dtype)?
        } else {
            wave12_scalar_dtype_code(x.dtype)?
        };
        let (x_buf, x_off_sz) = ensure_contiguous_rocm(self, &x, OP, "x")?;
        let (outer, axis, inner) = validate_dim_and_layout(x.shape, dim, OP)?;
        let slices = outer
            .checked_mul(inner)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: slices overflow usize")))?;
        let out_bytes = checked_bytes(slices, x.dtype.byte_size(), OP)?;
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
        let mut is_mean_i32 = i32::from(is_mean);
        let grid_x = checked_grid_1d(slices, OP)?;

        let mut args: [*mut c_void; 8] = [
            (&mut x_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut x_off as *mut u64).cast(),
            (&mut outer_u64 as *mut u64).cast(),
            (&mut axis_u64 as *mut u64).cast(),
            (&mut inner_u64 as *mut u64).cast(),
            (&mut is_mean_i32 as *mut i32).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_wave12_nan_reduce` in `HIP_WAVE12_NAN_REDUCE_SRC`;
        // all device buffers belong to `self.pool` and were bounds-verified above.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_wave12_nan_reduce",
                HIP_WAVE12_NAN_REDUCE_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_rocm(self) {
            mock_sim::sim_nan_reduce(
                x_buf.as_buf(),
                &out,
                x_off_sz,
                outer,
                axis,
                inner,
                is_mean,
                x.dtype,
            )?;
        }
        Ok(out)
    }

    /// 6. Launches `fire_hip_wave12_prod_fwd` along `dim`.
    pub fn run_wave12_prod_fwd(
        &self,
        x: TensorView<'_>,
        dim: usize,
        keepdim: bool,
    ) -> FireResult<RocmBuffer> {
        const OP: &str = "RocmContext::run_wave12_prod_fwd";
        let _ = keepdim;
        if is_wave13_ext_int(x.dtype) {
            return self.run_int_reduce17(x, dim, 1, x.dtype);
        }
        let mut dtype_code = wave12_scalar_dtype_code(x.dtype)?;
        let (x_buf, x_off_sz) = ensure_contiguous_rocm(self, &x, OP, "x")?;
        let (outer, axis, inner) = validate_dim_and_layout(x.shape, dim, OP)?;
        let slices = outer
            .checked_mul(inner)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: slices overflow usize")))?;
        let out_bytes = checked_bytes(slices, x.dtype.byte_size(), OP)?;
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
        let grid_x = checked_grid_1d(slices, OP)?;

        let mut args: [*mut c_void; 7] = [
            (&mut x_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut x_off as *mut u64).cast(),
            (&mut outer_u64 as *mut u64).cast(),
            (&mut axis_u64 as *mut u64).cast(),
            (&mut inner_u64 as *mut u64).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_wave12_prod_fwd` in `HIP_WAVE12_PROD_FWD_SRC`;
        // all device buffers belong to `self.pool` and were bounds-verified above.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_wave12_prod_fwd",
                HIP_WAVE12_PROD_FWD_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_rocm(self) {
            mock_sim::sim_prod_fwd(x_buf.as_buf(), &out, x_off_sz, outer, axis, inner, x.dtype)?;
        }
        Ok(out)
    }

    /// 7. Launches zero-safe `fire_hip_wave12_prod_bwd` along `dim`.
    pub fn run_wave12_prod_bwd(
        &self,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
        dim: usize,
    ) -> FireResult<RocmBuffer> {
        const OP: &str = "RocmContext::run_wave12_prod_bwd";
        let mut dtype_code = rocm_float_dtype_code(x.dtype)?;
        if grad_out.dtype != x.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: dtype mismatch (x={}, grad_out={})",
                x.dtype, grad_out.dtype
            )));
        }
        let (g_buf, g_off_sz) = ensure_contiguous_rocm(self, &grad_out, OP, "grad_out")?;
        let (x_buf, x_off_sz) = ensure_contiguous_rocm(self, &x, OP, "x")?;
        let (outer, axis, inner) = validate_dim_and_layout(x.shape, dim, OP)?;
        let slices = outer
            .checked_mul(inner)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: slices overflow usize")))?;
        if grad_out.numel() != slices {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: grad_out ({}) must have {slices} elements",
                grad_out.shape
            )));
        }
        let total = x.shape.checked_numel()?;
        let out_bytes = checked_bytes(total, x.dtype.byte_size(), OP)?;
        let grad_x = self.alloc_zeroed(out_bytes)?;
        if total == 0 {
            return Ok(grad_x);
        }

        let mut g_ptr = g_buf.device_ptr();
        let mut x_ptr = x_buf.device_ptr();
        let mut gx_ptr = grad_x.device_ptr();
        let mut g_off = checked_u64(g_off_sz, OP, "g_offset")?;
        let mut x_off = checked_u64(x_off_sz, OP, "x_offset")?;
        let mut outer_u64 = checked_u64(outer, OP, "outer")?;
        let mut axis_u64 = checked_u64(axis, OP, "axis")?;
        let mut inner_u64 = checked_u64(inner, OP, "inner")?;
        let grid_x = checked_grid_1d(slices, OP)?;

        let mut args: [*mut c_void; 9] = [
            (&mut g_ptr as *mut HipDevicePtr).cast(),
            (&mut x_ptr as *mut HipDevicePtr).cast(),
            (&mut gx_ptr as *mut HipDevicePtr).cast(),
            (&mut g_off as *mut u64).cast(),
            (&mut x_off as *mut u64).cast(),
            (&mut outer_u64 as *mut u64).cast(),
            (&mut axis_u64 as *mut u64).cast(),
            (&mut inner_u64 as *mut u64).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_wave12_prod_bwd` in `HIP_WAVE12_PROD_BWD_SRC`;
        // all device buffers belong to `self.pool` and were bounds-verified above.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_wave12_prod_bwd",
                HIP_WAVE12_PROD_BWD_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_rocm(self) {
            mock_sim::sim_prod_bwd(
                g_buf.as_buf(),
                x_buf.as_buf(),
                &grad_x,
                g_off_sz,
                x_off_sz,
                outer,
                axis,
                inner,
                x.dtype,
            )?;
        }
        Ok(grad_x)
    }

    /// 8. Launches broadcasted fused `addcmul` (`!is_div`) / `addcdiv` (`is_div`).
    pub fn run_wave12_addcmul_addcdiv(
        &self,
        input: TensorView<'_>,
        t1: TensorView<'_>,
        t2: TensorView<'_>,
        value: f64,
        is_div: bool,
    ) -> FireResult<RocmBuffer> {
        const OP: &str = "RocmContext::run_wave12_addcmul_addcdiv";
        let mut dtype_code = rocm_float_dtype_code(input.dtype)?;
        if t1.dtype != input.dtype || t2.dtype != input.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: dtype mismatch (input={}, t1={}, t2={})",
                input.dtype, t1.dtype, t2.dtype
            )));
        }
        let in_buf = require_rocm_view(self, &input, OP, "input", false)?;
        let t1_buf = require_rocm_view(self, &t1, OP, "t1", false)?;
        let t2_buf = require_rocm_view(self, &t2, OP, "t2", false)?;

        let s12 = Shape::broadcast(t1.shape, t2.shape)?;
        let out_shape = Shape::broadcast(input.shape, &s12)?;
        let in_strides = input.strides.expand(input.shape, &out_shape)?;
        let t1_strides = t1.strides.expand(t1.shape, &out_shape)?;
        let t2_strides = t2.strides.expand(t2.shape, &out_shape)?;

        let n = out_shape.checked_numel()?;
        let out_bytes = checked_bytes(n, input.dtype.byte_size(), OP)?;
        let out = self.alloc_zeroed(out_bytes)?;
        if n == 0 {
            return Ok(out);
        }

        let dense = input.shape == &out_shape
            && t1.shape == &out_shape
            && t2.shape == &out_shape
            && input.is_contiguous()
            && t1.is_contiguous()
            && t2.is_contiguous();

        let meta_buf = if dense {
            None
        } else {
            let r = out_shape.rank();
            let mut meta = Vec::with_capacity(r * 4);
            for &d in out_shape.dims() {
                meta.push(checked_u64(d, OP, "out_dim")?);
            }
            for &s in in_strides.as_slice() {
                meta.push(checked_u64(s, OP, "in_stride")?);
            }
            for &s in t1_strides.as_slice() {
                meta.push(checked_u64(s, OP, "t1_stride")?);
            }
            for &s in t2_strides.as_slice() {
                meta.push(checked_u64(s, OP, "t2_stride")?);
            }
            Some(self.alloc_from_bytes(&pack_u64_slice_bytes(&meta))?)
        };

        let mut in_ptr = in_buf.device_ptr();
        let mut t1_ptr = t1_buf.device_ptr();
        let mut t2_ptr = t2_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut meta_ptr: HipDevicePtr = meta_buf
            .as_ref()
            .map_or(ptr::null_mut(), RocmBuffer::device_ptr);
        let mut in_off = checked_u64(input.offset, OP, "in_offset")?;
        let mut t1_off = checked_u64(t1.offset, OP, "t1_offset")?;
        let mut t2_off = checked_u64(t2.offset, OP, "t2_offset")?;
        let mut n_u64 = checked_u64(n, OP, "n")?;
        let mut rank_u32 = if dense {
            0u32
        } else {
            checked_u32(out_shape.rank(), OP, "rank")?
        };
        let mut val_f32 = value as f32;
        let mut is_div_i32 = i32::from(is_div);
        let grid_x = checked_grid_1d(n, OP)?;

        let mut args: [*mut c_void; 13] = [
            (&mut in_ptr as *mut HipDevicePtr).cast(),
            (&mut t1_ptr as *mut HipDevicePtr).cast(),
            (&mut t2_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut meta_ptr as *mut HipDevicePtr).cast(),
            (&mut in_off as *mut u64).cast(),
            (&mut t1_off as *mut u64).cast(),
            (&mut t2_off as *mut u64).cast(),
            (&mut n_u64 as *mut u64).cast(),
            (&mut rank_u32 as *mut u32).cast(),
            (&mut val_f32 as *mut f32).cast(),
            (&mut is_div_i32 as *mut i32).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_wave12_binary_fused` in `HIP_WAVE12_BINARY_FUSED_SRC`;
        // `meta_buf` stays alive through synchronous kernel completion.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_wave12_binary_fused",
                HIP_WAVE12_BINARY_FUSED_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_rocm(self) {
            mock_sim::sim_addcmul_addcdiv(
                in_buf,
                t1_buf,
                t2_buf,
                &out,
                &out_shape,
                &in_strides,
                &t1_strides,
                &t2_strides,
                input.offset,
                t1.offset,
                t2.offset,
                value as f32,
                is_div,
                input.dtype,
            )?;
        }
        Ok(out)
    }

    /// 9. Launches `fire_hip_wave12_unary_pred` (`0=isnan`, `1=isinf`, `2=isfinite`,
    ///    `3=isposinf`, `4=isneginf`, `5=nan_to_num`, `6=isclose`, `7=signbit`).
    pub fn run_wave12_predicates(
        &self,
        x: TensorView<'_>,
        op_code: u32,
        nan: f64,
        posinf: f64,
        neginf: f64,
    ) -> FireResult<RocmBuffer> {
        const OP: &str = "RocmContext::run_wave12_predicates";
        if op_code > 7 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: unsupported predicate op_code {op_code} (expected 0..=7)"
            )));
        }
        if is_wave13_ext_int(x.dtype) {
            let _ = require_rocm_view(self, &x, OP, "x", false)?;
            let n = x.shape.checked_numel()?;
            match op_code {
                5 => return self.run_contiguous_copy(x),
                0 | 1 | 3 | 4 => return self.alloc_zeroed(n),
                2 => return self.alloc_from_bytes(&vec![1u8; n]),
                7 if x.dtype != DType::I16 => return self.alloc_zeroed(n),
                _ => {
                    let target = if x.dtype == DType::U64 {
                        DType::F32
                    } else {
                        DType::I64
                    };
                    let casted = self.run_cast_dtype(x, target)?;
                    let storage = StorageBuffer::Rocm(casted);
                    let strides = Strides::contiguous(x.shape);
                    let view = TensorView {
                        buf: &storage,
                        shape: x.shape,
                        strides: &strides,
                        offset: 0,
                        dtype: target,
                    };
                    return self.run_wave12_predicates(view, op_code, nan, posinf, neginf);
                }
            }
        }
        let mut dtype_code = wave12_scalar_dtype_code(x.dtype)?;
        let (x_buf, x_off_sz) = ensure_contiguous_rocm(self, &x, OP, "x")?;
        let n = x.shape.checked_numel()?;
        let out_elem_bytes = if op_code == 5 {
            x.dtype.byte_size()
        } else {
            1usize
        };
        let out_bytes = checked_bytes(n, out_elem_bytes, OP)?;
        let out = self.alloc_zeroed(out_bytes)?;
        if n == 0 {
            return Ok(out);
        }

        let mut x_ptr = x_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut x_off = checked_u64(x_off_sz, OP, "x_offset")?;
        let mut n_u64 = checked_u64(n, OP, "n")?;
        let mut op_u32 = op_code;
        let mut nan_f32 = nan as f32;
        let mut posinf_f32 = posinf as f32;
        let mut neginf_f32 = neginf as f32;
        let grid_x = checked_grid_1d(n, OP)?;

        let mut args: [*mut c_void; 9] = [
            (&mut x_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut x_off as *mut u64).cast(),
            (&mut n_u64 as *mut u64).cast(),
            (&mut op_u32 as *mut u32).cast(),
            (&mut nan_f32 as *mut f32).cast(),
            (&mut posinf_f32 as *mut f32).cast(),
            (&mut neginf_f32 as *mut f32).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_wave12_unary_pred` in `HIP_WAVE12_UNARY_PRED_SRC`;
        // all device buffers belong to `self.pool` and were bounds-verified above.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_wave12_unary_pred",
                HIP_WAVE12_UNARY_PRED_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_rocm(self) {
            mock_sim::sim_predicates(
                x_buf.as_buf(),
                &out,
                x_off_sz,
                n,
                op_code,
                nan_f32,
                posinf_f32,
                neginf_f32,
                x.dtype,
            )?;
        }
        Ok(out)
    }
}
