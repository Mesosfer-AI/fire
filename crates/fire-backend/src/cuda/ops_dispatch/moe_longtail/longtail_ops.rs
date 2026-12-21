//! Long-tail CUDA dispatchers (`kron`, `renorm`, `hardshrink`, `unfold1d_view_backward`).

use fire_types::{DType, FireError, FireResult, Shape};

use super::super::{
    arg_ptr, checked_elem_bytes, checked_u32, checked_u64, cuda_view_to_cpu,
    grid_1d_strided as grid_1d, is_mock_cuda, u64_slice_to_le_bytes, validate_strided_cuda_bounds,
    BLOCK_1D,
};
use crate::cpu::longtail_ops::{
    self, validate_hardshrink, validate_kron, validate_renorm, validate_unfold1d_view_backward,
};
use crate::cuda::kernels_moe_dtype17::{
    cuda_wave13_dtype17_code, cuda_wave13_float_dtype_code, CUDA_WAVE13_KRON_ND_SRC,
    CUDA_WAVE13_RENORM_LP_SRC,
};
use crate::cuda::pool::CudaBuffer;
use crate::cuda::CudaContext;
use crate::dispatch_surface::axis_layout;
use crate::{cpu_pool, rebind_view, TensorView};

impl CudaContext {
    /// Computes N-D Kronecker product `kron(a, b)` across all 17 dtypes natively on CUDA via
    /// `kron_nd_kernel`.
    pub fn run_kron(
        &self,
        a: TensorView<'_>,
        b: TensorView<'_>,
        out_dtype: DType,
    ) -> FireResult<(Shape, CudaBuffer)> {
        const OP: &str = "CudaContext::run_kron";
        let out_shape = validate_kron(&a, &b, out_dtype)?;
        let a_buf = self.require_cuda_buf_w13(&a, OP, "a")?;
        let b_buf = self.require_cuda_buf_w13(&b, OP, "b")?;
        validate_strided_cuda_bounds(a_buf, &a, OP, "a")?;
        validate_strided_cuda_bounds(b_buf, &b, OP, "b")?;

        let out_numel = out_shape.checked_numel()?;
        let out_bytes = checked_elem_bytes(out_numel, out_dtype.byte_size(), OP, "out")?;
        let mut out = self.pool.alloc_zeroed(out_bytes)?;
        if out_numel == 0 {
            return Ok((out_shape, out));
        }

        let a_dims = a.shape.dims();
        let b_dims = b.shape.dims();
        let a_strides = a.strides.as_slice();
        let b_strides = b.strides.as_slice();
        let out_dims = out_shape.dims();
        let max_rank = a_dims.len().max(b_dims.len());
        let pad_a = max_rank - a_dims.len();
        let pad_b = max_rank - b_dims.len();

        let meta_buf = if max_rank > 0 {
            let mut meta = Vec::with_capacity(max_rank.saturating_mul(4));
            for &d in out_dims {
                meta.push(checked_u64(d, OP, "out_dim")?);
            }
            for k in 0..max_rank {
                let st = if k < pad_a { 0 } else { a_strides[k - pad_a] };
                meta.push(checked_u64(st, OP, "a_stride")?);
            }
            for k in 0..max_rank {
                let bd = if k < pad_b { 1 } else { b_dims[k - pad_b] };
                meta.push(checked_u64(bd, OP, "b_dim")?);
            }
            for k in 0..max_rank {
                let st = if k < pad_b { 0 } else { b_strides[k - pad_b] };
                meta.push(checked_u64(st, OP, "b_stride")?);
            }
            Some(self.pool.alloc_from_bytes(&u64_slice_to_le_bytes(&meta))?)
        } else {
            None
        };

        let mut a_ptr = a_buf.device_ptr();
        let mut b_ptr = b_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut meta_ptr = meta_buf.as_ref().map_or(0u64, CudaBuffer::device_ptr);
        let mut a_off = checked_u64(a.offset, OP, "a_off")?;
        let mut b_off = checked_u64(b.offset, OP, "b_off")?;
        let mut out_n = checked_u64(out_numel, OP, "out_numel")?;
        let mut rank_u32 = checked_u32(max_rank, OP, "max_rank")?;
        let mut a_dt = cuda_wave13_dtype17_code(a.dtype);
        let mut b_dt = cuda_wave13_dtype17_code(b.dtype);
        let mut out_dt = cuda_wave13_dtype17_code(out_dtype);

        let mut args = [
            arg_ptr(&mut a_ptr),
            arg_ptr(&mut b_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut meta_ptr),
            arg_ptr(&mut a_off),
            arg_ptr(&mut b_off),
            arg_ptr(&mut out_n),
            arg_ptr(&mut rank_u32),
            arg_ptr(&mut a_dt),
            arg_ptr(&mut b_dt),
            arg_ptr(&mut out_dt),
        ];
        // SAFETY: All non-null buffers belong to `self.pool` with validated bounds; `meta_ptr`
        // is only dereferenced when `max_rank > 0`; `args` matches `kron_nd_kernel`.
        unsafe {
            self.launch_cached_kernel(
                "kron_nd_kernel",
                CUDA_WAVE13_KRON_ND_SRC,
                &[],
                grid_1d(out_numel, OP)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_cuda(self) {
            let ha = cuda_view_to_cpu(a)?;
            let hb = cuda_view_to_cpu(b)?;
            let (_, cpu_out) = longtail_ops::run_kron(
                cpu_pool(),
                rebind_view(a, &ha),
                rebind_view(b, &hb),
                out_dtype,
            )?;
            out.write_from_host_bytes(cpu_out.as_slice())?;
        }

        Ok((out_shape, out))
    }

    /// Executes PyTorch-exact sub-tensor Lp norm clamping `renorm(x, p, dim, maxnorm)` natively
    /// on CUDA via `renorm_lp_kernel`.
    pub fn run_renorm(
        &self,
        x: TensorView<'_>,
        p: f64,
        dim: usize,
        maxnorm: f64,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_renorm";
        validate_renorm(&x, p, dim, maxnorm)?;
        let mut dtype_code = cuda_wave13_float_dtype_code(x.dtype)?;
        let (x_buf, x_off_sz) = self.ensure_contiguous_cuda_w13(x, OP, "x")?;

        let numel = x.shape.checked_numel()?;
        let out_bytes = checked_elem_bytes(numel, x.dtype.byte_size(), OP, "out")?;
        let mut out = self.pool.alloc_zeroed(out_bytes)?;
        if numel == 0 {
            return Ok(out);
        }

        let (outer, axis_len, inner) = axis_layout(x.shape, dim)?;
        let mut x_ptr = x_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut x_off = checked_u64(x_off_sz, OP, "x_off")?;
        let mut outer_u64 = checked_u64(outer, OP, "outer")?;
        let mut axis_u64 = checked_u64(axis_len, OP, "axis_len")?;
        let mut inner_u64 = checked_u64(inner, OP, "inner")?;
        let mut p_f64 = p;
        let mut maxnorm_f64 = maxnorm;
        let mut args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut outer_u64),
            arg_ptr(&mut axis_u64),
            arg_ptr(&mut inner_u64),
            arg_ptr(&mut p_f64),
            arg_ptr(&mut maxnorm_f64),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: All buffers belong to `self.pool` with validated capacities; `args` matches
        // `renorm_lp_kernel` in `CUDA_WAVE13_RENORM_LP_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "renorm_lp_kernel",
                CUDA_WAVE13_RENORM_LP_SRC,
                &[],
                grid_1d(axis_len, OP)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_cuda(self) {
            let hx = cuda_view_to_cpu(x)?;
            let cpu_out =
                longtail_ops::run_renorm(cpu_pool(), rebind_view(x, &hx), p, dim, maxnorm)?;
            out.write_from_host_bytes(cpu_out.as_slice())?;
        }

        Ok(out)
    }

    /// Executes exact PyTorch-parity VJP `renorm_backward(grad_out, x, p, dim, maxnorm)` natively
    /// on CUDA via `renorm_lp_bwd_kernel`.
    pub fn run_renorm_backward(
        &self,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
        p: f64,
        dim: usize,
        maxnorm: f64,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_renorm_backward";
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
        let mut dtype_code = cuda_wave13_float_dtype_code(x.dtype)?;
        let (go_buf, go_off_sz) = self.ensure_contiguous_cuda_w13(grad_out, OP, "grad_out")?;
        let (x_buf, x_off_sz) = self.ensure_contiguous_cuda_w13(x, OP, "x")?;

        let numel = x.shape.checked_numel()?;
        let out_bytes = checked_elem_bytes(numel, x.dtype.byte_size(), OP, "grad_in")?;
        let mut grad_in = self.pool.alloc_zeroed(out_bytes)?;
        if numel == 0 {
            return Ok(grad_in);
        }

        let (outer, axis_len, inner) = axis_layout(x.shape, dim)?;
        let mut go_ptr = go_buf.device_ptr();
        let mut x_ptr = x_buf.device_ptr();
        let mut gi_ptr = grad_in.device_ptr();
        let mut go_off = checked_u64(go_off_sz, OP, "go_off")?;
        let mut x_off = checked_u64(x_off_sz, OP, "x_off")?;
        let mut outer_u64 = checked_u64(outer, OP, "outer")?;
        let mut axis_u64 = checked_u64(axis_len, OP, "axis_len")?;
        let mut inner_u64 = checked_u64(inner, OP, "inner")?;
        let mut p_f64 = p;
        let mut maxnorm_f64 = maxnorm;
        let mut args = [
            arg_ptr(&mut go_ptr),
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut gi_ptr),
            arg_ptr(&mut go_off),
            arg_ptr(&mut x_off),
            arg_ptr(&mut outer_u64),
            arg_ptr(&mut axis_u64),
            arg_ptr(&mut inner_u64),
            arg_ptr(&mut p_f64),
            arg_ptr(&mut maxnorm_f64),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: All buffers belong to `self.pool` with validated capacities; `args` matches
        // `renorm_lp_bwd_kernel` in `CUDA_WAVE13_RENORM_LP_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "renorm_lp_bwd_kernel",
                CUDA_WAVE13_RENORM_LP_SRC,
                &[],
                grid_1d(axis_len, OP)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_cuda(self) {
            let hgo = cuda_view_to_cpu(grad_out)?;
            let hx = cuda_view_to_cpu(x)?;
            let cpu_out = longtail_ops::run_renorm_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                rebind_view(x, &hx),
                p,
                dim,
                maxnorm,
            )?;
            grad_in.write_from_host_bytes(cpu_out.as_slice())?;
        }

        Ok(grad_in)
    }

    /// Executes `hardshrink(x, lambd)` natively on CUDA via `hardshrink_fwd_kernel`.
    pub fn run_hardshrink(&self, x: TensorView<'_>, lambd: f64) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_hardshrink";
        validate_hardshrink(&x, lambd)?;
        let mut dtype_code = cuda_wave13_float_dtype_code(x.dtype)?;
        let (x_buf, x_off_sz) = self.ensure_contiguous_cuda_w13(x, OP, "x")?;

        let numel = x.shape.checked_numel()?;
        let out_bytes = checked_elem_bytes(numel, x.dtype.byte_size(), OP, "out")?;
        let mut out = self.pool.alloc_zeroed(out_bytes)?;
        if numel == 0 {
            return Ok(out);
        }

        let mut x_ptr = x_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut x_off = checked_u64(x_off_sz, OP, "x_off")?;
        let mut n_u64 = checked_u64(numel, OP, "n")?;
        let mut lambd_f64 = lambd;
        let mut args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut lambd_f64),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: All buffers belong to `self.pool` with validated capacities; `args` matches
        // `hardshrink_fwd_kernel` in `CUDA_WAVE13_RENORM_LP_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "hardshrink_fwd_kernel",
                CUDA_WAVE13_RENORM_LP_SRC,
                &[],
                grid_1d(numel, OP)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_cuda(self) {
            let hx = cuda_view_to_cpu(x)?;
            let cpu_out = longtail_ops::run_hardshrink(cpu_pool(), rebind_view(x, &hx), lambd)?;
            out.write_from_host_bytes(cpu_out.as_slice())?;
        }

        Ok(out)
    }

    /// Executes `hardshrink_backward(grad_out, x, lambd)` natively on CUDA via
    /// `hardshrink_bwd_kernel`.
    pub fn run_hardshrink_backward(
        &self,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
        lambd: f64,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_hardshrink_backward";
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
        let mut dtype_code = cuda_wave13_float_dtype_code(x.dtype)?;
        let (go_buf, go_off_sz) = self.ensure_contiguous_cuda_w13(grad_out, OP, "grad_out")?;
        let (x_buf, x_off_sz) = self.ensure_contiguous_cuda_w13(x, OP, "x")?;

        let numel = x.shape.checked_numel()?;
        let out_bytes = checked_elem_bytes(numel, x.dtype.byte_size(), OP, "grad_in")?;
        let mut grad_in = self.pool.alloc_zeroed(out_bytes)?;
        if numel == 0 {
            return Ok(grad_in);
        }

        let mut go_ptr = go_buf.device_ptr();
        let mut x_ptr = x_buf.device_ptr();
        let mut gi_ptr = grad_in.device_ptr();
        let mut go_off = checked_u64(go_off_sz, OP, "go_off")?;
        let mut x_off = checked_u64(x_off_sz, OP, "x_off")?;
        let mut n_u64 = checked_u64(numel, OP, "n")?;
        let mut lambd_f64 = lambd;
        let mut args = [
            arg_ptr(&mut go_ptr),
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut gi_ptr),
            arg_ptr(&mut go_off),
            arg_ptr(&mut x_off),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut lambd_f64),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: All buffers belong to `self.pool` with validated capacities; `args` matches
        // `hardshrink_bwd_kernel` in `CUDA_WAVE13_RENORM_LP_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "hardshrink_bwd_kernel",
                CUDA_WAVE13_RENORM_LP_SRC,
                &[],
                grid_1d(numel, OP)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_cuda(self) {
            let hgo = cuda_view_to_cpu(grad_out)?;
            let hx = cuda_view_to_cpu(x)?;
            let cpu_out = longtail_ops::run_hardshrink_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                rebind_view(x, &hx),
                lambd,
            )?;
            grad_in.write_from_host_bytes(cpu_out.as_slice())?;
        }

        Ok(grad_in)
    }

    /// Executes `Tensor::unfold(dim, size, step)` view backward natively on CUDA via race-free
    /// gather-by-input-element `unfold1d_view_backward_kernel` (all float + complex dtypes).
    pub fn run_unfold1d_view_backward(
        &self,
        grad_out: TensorView<'_>,
        in_shape: &Shape,
        dim: usize,
        size: usize,
        step: usize,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_unfold1d_view_backward";
        let (outer, in_dim_len, inner, num_windows) =
            validate_unfold1d_view_backward(&grad_out, in_shape, dim, size, step)?;
        let (go_buf, go_off_sz) = self.ensure_contiguous_cuda_w13(grad_out, OP, "grad_out")?;

        let in_numel = in_shape.checked_numel()?;
        let out_bytes = checked_elem_bytes(in_numel, grad_out.dtype.byte_size(), OP, "grad_in")?;
        let mut grad_in = self.pool.alloc_zeroed(out_bytes)?;
        if in_numel == 0 || size == 0 || num_windows == 0 {
            return Ok(grad_in);
        }

        let mut go_ptr = go_buf.device_ptr();
        let mut gi_ptr = grad_in.device_ptr();
        let mut go_off = checked_u64(go_off_sz, OP, "go_off")?;
        let mut outer_u64 = checked_u64(outer, OP, "outer")?;
        let mut in_dim_u64 = checked_u64(in_dim_len, OP, "in_dim_len")?;
        let mut inner_u64 = checked_u64(inner, OP, "inner")?;
        let mut nw_u64 = checked_u64(num_windows, OP, "num_windows")?;
        let mut sz_u64 = checked_u64(size, OP, "size")?;
        let mut st_u64 = checked_u64(step, OP, "step")?;
        let mut dt17 = cuda_wave13_dtype17_code(grad_out.dtype);

        let mut args = [
            arg_ptr(&mut go_ptr),
            arg_ptr(&mut gi_ptr),
            arg_ptr(&mut go_off),
            arg_ptr(&mut outer_u64),
            arg_ptr(&mut in_dim_u64),
            arg_ptr(&mut inner_u64),
            arg_ptr(&mut nw_u64),
            arg_ptr(&mut sz_u64),
            arg_ptr(&mut st_u64),
            arg_ptr(&mut dt17),
        ];
        // SAFETY: All buffers belong to `self.pool` with validated capacities; `args` matches
        // `unfold1d_view_backward_kernel` in `CUDA_WAVE13_KRON_ND_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "unfold1d_view_backward_kernel",
                CUDA_WAVE13_KRON_ND_SRC,
                &[],
                grid_1d(in_numel, OP)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_cuda(self) {
            let hgo = cuda_view_to_cpu(grad_out)?;
            let cpu_out = longtail_ops::run_unfold1d_view_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                in_shape,
                dim,
                size,
                step,
            )?;
            grad_in.write_from_host_bytes(cpu_out.as_slice())?;
        }

        Ok(grad_in)
    }
}
