//! ROCm runtime dispatch for Kronecker product, Lp renorm (fwd/bwd), hardshrink (fwd/bwd),
//! and 1D unfold view backward.

use std::ffi::c_void;

use fire_types::{DType, FireError, FireResult, Shape};

use super::super::{
    checked_bytes, checked_grid_1d, checked_u32, checked_u64, ensure_contiguous_rocm_w13,
    is_mock_rocm, pack_u64_slice_bytes as pack_u64_le, require_rocm_view_w13 as require_rocm_view,
    BLOCK_1D,
};
use super::rocm_view_to_cpu_storage;
use crate::cpu::longtail_ops::{
    self as cpu_lt, validate_hardshrink, validate_kron, validate_renorm,
    validate_unfold1d_view_backward,
};
use crate::dispatch_surface::axis_layout;
use crate::rocm::driver::HipDevicePtr;
use crate::rocm::kernels_moe_dtype17::{
    wave13_dtype17_code, HIP_WAVE13_KRON_ND_SRC, HIP_WAVE13_RENORM_LP_SRC,
};
use crate::rocm::kernels_spatial_bwd::{wave13_float_dtype_code, HIP_WAVE13_COL2IM_FOLD2D_SRC};
use crate::rocm::pool::RocmBuffer;
use crate::rocm::RocmContext;
use crate::{cpu_pool, rebind_view, TensorView};

impl RocmContext {
    // 10. N-D Kronecker Product (`kron_nd_kernel`)

    /// Launches native HIPRTC N-D Kronecker product across all 17 Fire dtypes.
    pub fn run_kron(
        &self,
        a: TensorView<'_>,
        b: TensorView<'_>,
        out_dtype: DType,
    ) -> FireResult<(Shape, RocmBuffer)> {
        const OP: &str = "RocmContext::run_kron";
        let out_shape = validate_kron(&a, &b, out_dtype)?;
        let a_buf = require_rocm_view(self, &a, OP, "a")?;
        let b_buf = require_rocm_view(self, &b, OP, "b")?;

        let out_numel = out_shape.checked_numel()?;
        let out = self.alloc_zeroed(checked_bytes(out_numel, out_dtype.byte_size(), OP)?)?;
        if out_numel == 0 {
            return Ok((out_shape, out));
        }

        let rank = out_shape.rank();
        let a_dims = a.shape.dims();
        let b_dims = b.shape.dims();
        let a_strides = a.strides.as_slice();
        let b_strides = b.strides.as_slice();
        let a_pad = rank.saturating_sub(a_dims.len());
        let b_pad = rank.saturating_sub(b_dims.len());

        let mut meta = Vec::with_capacity(rank.saturating_mul(4).max(1));
        for d in 0..rank {
            meta.push(out_shape.dims()[d] as u64);
        }
        for d in 0..rank {
            let bd = if d < b_pad { 1 } else { b_dims[d - b_pad] };
            meta.push(bd as u64);
        }
        for d in 0..rank {
            let as_d = if d < a_pad { 0 } else { a_strides[d - a_pad] };
            meta.push(as_d as u64);
        }
        for d in 0..rank {
            let bs_d = if d < b_pad { 0 } else { b_strides[d - b_pad] };
            meta.push(bs_d as u64);
        }
        if meta.is_empty() {
            meta.push(0);
        }
        let meta_buf = self.alloc_from_bytes(&pack_u64_le(&meta))?;

        let mut a_ptr = a_buf.device_ptr();
        let mut b_ptr = b_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut meta_ptr = meta_buf.device_ptr();
        let mut a_off = checked_u64(a.offset, OP, "a_offset")?;
        let mut b_off = checked_u64(b.offset, OP, "b_offset")?;
        let mut total_u = checked_u64(out_numel, OP, "total")?;
        let mut rank_u = checked_u32(rank, OP, "rank")?;
        let mut a_dt = wave13_dtype17_code(a.dtype);
        let mut b_dt = wave13_dtype17_code(b.dtype);
        let mut out_dt = wave13_dtype17_code(out_dtype);
        let grid_x = checked_grid_1d(out_numel, OP)?;

        let mut args: [*mut c_void; 11] = [
            (&mut a_ptr as *mut HipDevicePtr).cast(),
            (&mut b_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut meta_ptr as *mut HipDevicePtr).cast(),
            (&mut a_off as *mut u64).cast(),
            (&mut b_off as *mut u64).cast(),
            (&mut total_u as *mut u64).cast(),
            (&mut rank_u as *mut u32).cast(),
            (&mut a_dt as *mut i32).cast(),
            (&mut b_dt as *mut i32).cast(),
            (&mut out_dt as *mut i32).cast(),
        ];
        // SAFETY: `args` matches `kron_nd_kernel` in `HIP_WAVE13_KRON_ND_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "kron_nd_kernel",
                HIP_WAVE13_KRON_ND_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_rocm(self) {
            let ha = rocm_view_to_cpu_storage(a, OP, "a")?;
            let hb = rocm_view_to_cpu_storage(b, OP, "b")?;
            let (_, cpu_out) = cpu_lt::run_kron(
                cpu_pool(),
                rebind_view(a, &ha),
                rebind_view(b, &hb),
                out_dtype,
            )?;
            out.write_from_host_bytes(cpu_out.as_slice())?;
        }

        Ok((out_shape, out))
    }

    // 11–12. Renorm Lp Forward & Backward (`renorm_lp_kernel`, `renorm_lp_bwd_kernel`)

    /// Launches native HIPRTC `renorm(x, p, dim, maxnorm)` matching PyTorch's `eps = 1e-7`.
    pub fn run_renorm(
        &self,
        x: TensorView<'_>,
        p: f64,
        dim: usize,
        maxnorm: f64,
    ) -> FireResult<RocmBuffer> {
        const OP: &str = "RocmContext::run_renorm";
        validate_renorm(&x, p, dim, maxnorm)?;
        let mut dtype_code = wave13_float_dtype_code(x.dtype)?;
        let (x_buf, x_off_sz) = ensure_contiguous_rocm_w13(self, &x, OP, "x")?;
        let (outer, dim_size, inner) = axis_layout(x.shape, dim)?;

        let numel = x.shape.checked_numel()?;
        let out = self.alloc_zeroed(checked_bytes(numel, x.dtype.byte_size(), OP)?)?;
        if numel == 0 || dim_size == 0 {
            return Ok(out);
        }

        let mut x_ptr = x_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut x_off = checked_u64(x_off_sz, OP, "x_offset")?;
        let mut outer_u = checked_u64(outer, OP, "outer")?;
        let mut dim_u = checked_u64(dim_size, OP, "dim_size")?;
        let mut inner_u = checked_u64(inner, OP, "inner")?;
        let mut p_val = p;
        let mut p_is_inf = i32::from(p.is_infinite());
        let mut maxnorm_val = maxnorm;
        let grid_x = checked_grid_1d(dim_size, OP)?;

        let mut args: [*mut c_void; 10] = [
            (&mut x_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut x_off as *mut u64).cast(),
            (&mut outer_u as *mut u64).cast(),
            (&mut dim_u as *mut u64).cast(),
            (&mut inner_u as *mut u64).cast(),
            (&mut p_val as *mut f64).cast(),
            (&mut p_is_inf as *mut i32).cast(),
            (&mut maxnorm_val as *mut f64).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];
        // SAFETY: `args` matches `renorm_lp_kernel` in `HIP_WAVE13_RENORM_LP_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "renorm_lp_kernel",
                HIP_WAVE13_RENORM_LP_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_rocm(self) {
            let hx = rocm_view_to_cpu_storage(x, OP, "x")?;
            let cpu_out = cpu_lt::run_renorm(cpu_pool(), rebind_view(x, &hx), p, dim, maxnorm)?;
            out.write_from_host_bytes(cpu_out.as_slice())?;
        }

        Ok(out)
    }

    /// Launches native HIPRTC analytical VJP for `renorm(x, p, dim, maxnorm)`.
    pub fn run_renorm_backward(
        &self,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
        p: f64,
        dim: usize,
        maxnorm: f64,
    ) -> FireResult<RocmBuffer> {
        const OP: &str = "RocmContext::run_renorm_backward";
        validate_renorm(&x, p, dim, maxnorm)?;
        if grad_out.shape != x.shape {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: grad_out shape {} does not match x shape {}",
                grad_out.shape, x.shape
            )));
        }
        if grad_out.dtype != x.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: grad_out dtype {} does not match x dtype {}",
                grad_out.dtype, x.dtype
            )));
        }
        let mut dtype_code = wave13_float_dtype_code(x.dtype)?;
        let (go_buf, go_off_sz) = ensure_contiguous_rocm_w13(self, &grad_out, OP, "grad_out")?;
        let (x_buf, x_off_sz) = ensure_contiguous_rocm_w13(self, &x, OP, "x")?;
        let (outer, dim_size, inner) = axis_layout(x.shape, dim)?;

        let numel = x.shape.checked_numel()?;
        let gx = self.alloc_zeroed(checked_bytes(numel, x.dtype.byte_size(), OP)?)?;
        if numel == 0 || dim_size == 0 {
            return Ok(gx);
        }

        let mut go_ptr = go_buf.device_ptr();
        let mut x_ptr = x_buf.device_ptr();
        let mut gx_ptr = gx.device_ptr();
        let mut go_off = checked_u64(go_off_sz, OP, "go_offset")?;
        let mut x_off = checked_u64(x_off_sz, OP, "x_offset")?;
        let mut outer_u = checked_u64(outer, OP, "outer")?;
        let mut dim_u = checked_u64(dim_size, OP, "dim_size")?;
        let mut inner_u = checked_u64(inner, OP, "inner")?;
        let mut p_val = p;
        let mut p_is_inf = i32::from(p.is_infinite());
        let mut maxnorm_val = maxnorm;
        let grid_x = checked_grid_1d(dim_size, OP)?;

        let mut args: [*mut c_void; 12] = [
            (&mut go_ptr as *mut HipDevicePtr).cast(),
            (&mut x_ptr as *mut HipDevicePtr).cast(),
            (&mut gx_ptr as *mut HipDevicePtr).cast(),
            (&mut go_off as *mut u64).cast(),
            (&mut x_off as *mut u64).cast(),
            (&mut outer_u as *mut u64).cast(),
            (&mut dim_u as *mut u64).cast(),
            (&mut inner_u as *mut u64).cast(),
            (&mut p_val as *mut f64).cast(),
            (&mut p_is_inf as *mut i32).cast(),
            (&mut maxnorm_val as *mut f64).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];
        // SAFETY: `args` matches `renorm_lp_bwd_kernel` in `HIP_WAVE13_RENORM_LP_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "renorm_lp_bwd_kernel",
                HIP_WAVE13_RENORM_LP_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_rocm(self) {
            let hgo = rocm_view_to_cpu_storage(grad_out, OP, "grad_out")?;
            let hx = rocm_view_to_cpu_storage(x, OP, "x")?;
            let cpu_out = cpu_lt::run_renorm_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                rebind_view(x, &hx),
                p,
                dim,
                maxnorm,
            )?;
            gx.write_from_host_bytes(cpu_out.as_slice())?;
        }

        Ok(gx)
    }

    // 13–14. Hardshrink Forward & Backward (`hardshrink_{fwd,bwd}_kernel`)

    /// Launches native HIPRTC `hardshrink(x, lambd)`.
    pub fn run_hardshrink(&self, x: TensorView<'_>, lambd: f64) -> FireResult<RocmBuffer> {
        const OP: &str = "RocmContext::run_hardshrink";
        validate_hardshrink(&x, lambd)?;
        let mut dtype_code = wave13_float_dtype_code(x.dtype)?;
        let (x_buf, x_off_sz) = ensure_contiguous_rocm_w13(self, &x, OP, "x")?;

        let numel = x.shape.checked_numel()?;
        let out = self.alloc_zeroed(checked_bytes(numel, x.dtype.byte_size(), OP)?)?;
        if numel == 0 {
            return Ok(out);
        }

        let mut x_ptr = x_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut x_off = checked_u64(x_off_sz, OP, "x_offset")?;
        let mut n_u = checked_u64(numel, OP, "n")?;
        let mut lambd_val = lambd;
        let grid_x = checked_grid_1d(numel, OP)?;

        let mut args: [*mut c_void; 6] = [
            (&mut x_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut x_off as *mut u64).cast(),
            (&mut n_u as *mut u64).cast(),
            (&mut lambd_val as *mut f64).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];
        // SAFETY: `args` matches `hardshrink_fwd_kernel` in `HIP_WAVE13_RENORM_LP_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "hardshrink_fwd_kernel",
                HIP_WAVE13_RENORM_LP_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_rocm(self) {
            let hx = rocm_view_to_cpu_storage(x, OP, "x")?;
            let cpu_out = cpu_lt::run_hardshrink(cpu_pool(), rebind_view(x, &hx), lambd)?;
            out.write_from_host_bytes(cpu_out.as_slice())?;
        }

        Ok(out)
    }

    /// Launches native HIPRTC `hardshrink_backward(grad_out, x, lambd)`.
    pub fn run_hardshrink_backward(
        &self,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
        lambd: f64,
    ) -> FireResult<RocmBuffer> {
        const OP: &str = "RocmContext::run_hardshrink_backward";
        validate_hardshrink(&x, lambd)?;
        if grad_out.shape != x.shape {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: grad_out shape {} does not match x shape {}",
                grad_out.shape, x.shape
            )));
        }
        if grad_out.dtype != x.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: grad_out dtype {} does not match x dtype {}",
                grad_out.dtype, x.dtype
            )));
        }
        let mut dtype_code = wave13_float_dtype_code(x.dtype)?;
        let (go_buf, go_off_sz) = ensure_contiguous_rocm_w13(self, &grad_out, OP, "grad_out")?;
        let (x_buf, x_off_sz) = ensure_contiguous_rocm_w13(self, &x, OP, "x")?;

        let numel = x.shape.checked_numel()?;
        let gx = self.alloc_zeroed(checked_bytes(numel, x.dtype.byte_size(), OP)?)?;
        if numel == 0 {
            return Ok(gx);
        }

        let mut go_ptr = go_buf.device_ptr();
        let mut x_ptr = x_buf.device_ptr();
        let mut gx_ptr = gx.device_ptr();
        let mut go_off = checked_u64(go_off_sz, OP, "go_offset")?;
        let mut x_off = checked_u64(x_off_sz, OP, "x_offset")?;
        let mut n_u = checked_u64(numel, OP, "n")?;
        let mut lambd_val = lambd;
        let grid_x = checked_grid_1d(numel, OP)?;

        let mut args: [*mut c_void; 8] = [
            (&mut go_ptr as *mut HipDevicePtr).cast(),
            (&mut x_ptr as *mut HipDevicePtr).cast(),
            (&mut gx_ptr as *mut HipDevicePtr).cast(),
            (&mut go_off as *mut u64).cast(),
            (&mut x_off as *mut u64).cast(),
            (&mut n_u as *mut u64).cast(),
            (&mut lambd_val as *mut f64).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];
        // SAFETY: `args` matches `hardshrink_bwd_kernel` in `HIP_WAVE13_RENORM_LP_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "hardshrink_bwd_kernel",
                HIP_WAVE13_RENORM_LP_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_rocm(self) {
            let hgo = rocm_view_to_cpu_storage(grad_out, OP, "grad_out")?;
            let hx = rocm_view_to_cpu_storage(x, OP, "x")?;
            let cpu_out = cpu_lt::run_hardshrink_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                rebind_view(x, &hx),
                lambd,
            )?;
            gx.write_from_host_bytes(cpu_out.as_slice())?;
        }

        Ok(gx)
    }

    // 15. Unfold 1D View Backward (`unfold1d_view_bwd_kernel`)

    /// Launches native HIPRTC backward for `Tensor.unfold(dim, size, step)` (float & complex).
    pub fn run_unfold1d_view_backward(
        &self,
        grad_out: TensorView<'_>,
        in_shape: &Shape,
        dim: usize,
        size: usize,
        step: usize,
    ) -> FireResult<RocmBuffer> {
        const OP: &str = "RocmContext::run_unfold1d_view_backward";
        let (outer, dim_len, inner, num_windows) =
            validate_unfold1d_view_backward(&grad_out, in_shape, dim, size, step)?;
        let mut dtype_code = match grad_out.dtype {
            DType::Complex64 => 6,
            DType::Complex128 => 7,
            other => wave13_float_dtype_code(other)?,
        };
        let (go_buf, go_off_sz) = ensure_contiguous_rocm_w13(self, &grad_out, OP, "grad_out")?;

        let in_numel = in_shape.checked_numel()?;
        let gx = self.alloc_zeroed(checked_bytes(in_numel, grad_out.dtype.byte_size(), OP)?)?;
        if in_numel == 0 || num_windows == 0 || size == 0 {
            return Ok(gx);
        }

        let mut go_ptr = go_buf.device_ptr();
        let mut gx_ptr = gx.device_ptr();
        let mut go_off = checked_u64(go_off_sz, OP, "go_offset")?;
        let mut outer_u = checked_u64(outer, OP, "outer")?;
        let mut dim_len_u = checked_u64(dim_len, OP, "dim_len")?;
        let mut inner_u = checked_u64(inner, OP, "inner")?;
        let mut nwin_u = checked_u64(num_windows, OP, "num_windows")?;
        let mut size_u = checked_u64(size, OP, "win_size")?;
        let mut step_u = checked_u64(step, OP, "step")?;
        let grid_x = checked_grid_1d(in_numel, OP)?;

        let mut args: [*mut c_void; 10] = [
            (&mut go_ptr as *mut HipDevicePtr).cast(),
            (&mut gx_ptr as *mut HipDevicePtr).cast(),
            (&mut go_off as *mut u64).cast(),
            (&mut outer_u as *mut u64).cast(),
            (&mut dim_len_u as *mut u64).cast(),
            (&mut inner_u as *mut u64).cast(),
            (&mut nwin_u as *mut u64).cast(),
            (&mut size_u as *mut u64).cast(),
            (&mut step_u as *mut u64).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];
        // SAFETY: `args` matches `unfold1d_view_bwd_kernel` in `HIP_WAVE13_COL2IM_FOLD2D_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "unfold1d_view_bwd_kernel",
                HIP_WAVE13_COL2IM_FOLD2D_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_rocm(self) {
            let hgo = rocm_view_to_cpu_storage(grad_out, OP, "grad_out")?;
            let cpu_out = cpu_lt::run_unfold1d_view_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                in_shape,
                dim,
                size,
                step,
            )?;
            gx.write_from_host_bytes(cpu_out.as_slice())?;
        }

        Ok(gx)
    }
}
