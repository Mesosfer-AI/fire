//! CUDA axis reductions (`logsumexp`, `amax`/`amin`, `nan_reduce`, `prod`), fused
//! `addcmul`/`addcdiv`, and elementwise predicate dispatchers.

use fire_types::{DType, FireError, FireResult, Shape, Strides};

use super::super::{
    arg_ptr, checked_elem_bytes, checked_u32, checked_u64, cuda_buf_to_cpu_storage,
    cuda_view_to_cpu, grid_1d_unclamped as grid_1d, is_mock_cuda, u64_slice_to_le_bytes,
    validate_strided_cuda_bounds, CudaBufRef, BLOCK_1D,
};
use super::axis_layout;
use crate::cpu::dropin_ops::{run_dropin_pred, run_nan_reduce_dim};
use crate::cpu::elementwise::run_nan_to_num;
use crate::cpu::reduce::reduce_output_shape;
use crate::cpu::surface_ops::{
    run_addcdiv, run_addcmul, run_amax, run_amax_amin_backward, run_amin, run_logsumexp, run_prod,
    run_prod_backward,
};
use crate::cpu::{read_float_at, write_float_at};
use crate::cuda::kernels::cuda_float_dtype_code;
use crate::cuda::kernels_moe_dtype17::{cuda_wave13_dtype17_code, CUDA_WAVE13_RENORM_LP_SRC};
use crate::cuda::kernels_reduce_scatter::{
    CUDA_WAVE12_AMAX_AMIN_BWD_SRC, CUDA_WAVE12_AMAX_AMIN_FWD_SRC, CUDA_WAVE12_BINARY_FUSED_SRC,
    CUDA_WAVE12_LOGSUMEXP_BWD_SRC, CUDA_WAVE12_LOGSUMEXP_FWD_SRC, CUDA_WAVE12_NAN_REDUCE_SRC,
    CUDA_WAVE12_PROD_BWD_SRC, CUDA_WAVE12_PROD_FWD_SRC, CUDA_WAVE12_UNARY_PRED_SRC,
};
use crate::cuda::pool::CudaBuffer;
use crate::cuda::CudaContext;
use crate::dispatch_dropin::DropinPredOp;
use crate::{cpu_pool, rebind_view, TensorView};

#[inline]
fn wave12_pred_dtype_code(dtype: DType, op: &str) -> FireResult<i32> {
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
            "{op}: unsupported dtype {other}"
        ))),
    }
}

#[inline]
fn validate_reduced_shape_cuda(
    view_shape: &Shape,
    x_shape: &Shape,
    dim: usize,
    role: &str,
    op: &str,
) -> FireResult<()> {
    if x_shape.rank() == 0 {
        if dim != 0 {
            return Err(FireError::InvalidArgument(format!(
                "{op}: dimension {dim} out of range for 0-D scalar"
            )));
        }
        let scalar = Shape::scalar();
        if view_shape == &scalar {
            return Ok(());
        }
        return Err(FireError::ShapeMismatch(format!(
            "{op}: {role} shape {view_shape} does not match reduced scalar shape [] for 0-D input"
        )));
    }
    let keep_shape = reduce_output_shape(x_shape, dim, true)?;
    let drop_shape = reduce_output_shape(x_shape, dim, false)?;
    if view_shape == &keep_shape || view_shape == &drop_shape {
        Ok(())
    } else {
        Err(FireError::ShapeMismatch(format!(
            "{op}: {role} shape {view_shape} does not match reduced shape {keep_shape} or {drop_shape} for input {x_shape} along dim {dim}"
        )))
    }
}

fn read_int_as_f32(bytes: &[u8], dtype: DType, idx: usize) -> FireResult<f32> {
    let sz = dtype.byte_size();
    let start = idx
        .checked_mul(sz)
        .ok_or_else(|| FireError::OutOfBounds(format!("read_int_as_f32: index {idx} overflow")))?;
    let end = start.checked_add(sz).ok_or_else(|| {
        FireError::OutOfBounds(format!("read_int_as_f32: index {idx} end overflow"))
    })?;
    let sl = bytes.get(start..end).ok_or_else(|| {
        FireError::OutOfBounds(format!(
            "read_int_as_f32: {start}..{end} out of bounds for {} bytes",
            bytes.len()
        ))
    })?;
    let val = match dtype {
        DType::I16 => f32::from(i16::from_le_bytes([sl[0], sl[1]])),
        DType::U16 => f32::from(u16::from_le_bytes([sl[0], sl[1]])),
        DType::I32 => i32::from_le_bytes([sl[0], sl[1], sl[2], sl[3]]) as f32,
        DType::U32 => u32::from_le_bytes([sl[0], sl[1], sl[2], sl[3]]) as f32,
        DType::I64 => {
            i64::from_le_bytes([sl[0], sl[1], sl[2], sl[3], sl[4], sl[5], sl[6], sl[7]]) as f32
        }
        DType::U64 => {
            u64::from_le_bytes([sl[0], sl[1], sl[2], sl[3], sl[4], sl[5], sl[6], sl[7]]) as f32
        }
        DType::I8 => f32::from(sl[0] as i8),
        DType::U8 => f32::from(sl[0]),
        DType::Bool => {
            if sl[0] != 0 {
                1.0
            } else {
                0.0
            }
        }
        other => {
            return Err(FireError::DTypeMismatch(format!(
                "read_int_as_f32: unexpected dtype {other}"
            )));
        }
    };
    Ok(val)
}

fn mock_logsumexp_bwd(
    go: (&CudaBuffer, usize),
    x: (&CudaBuffer, usize),
    lse: (&CudaBuffer, usize),
    layout: (usize, usize, usize),
    dtype: DType,
    out: &mut CudaBuffer,
) -> FireResult<()> {
    let (outer, axis_len, inner) = layout;
    let total = outer * axis_len * inner;
    let go_bytes = go.0.read_to_host_bytes()?;
    let x_bytes = x.0.read_to_host_bytes()?;
    let lse_bytes = lse.0.read_to_host_bytes()?;
    let mut dst = vec![0u8; out.len()];
    for gid in 0..total {
        let i = gid % inner;
        let o = (gid / inner) / axis_len;
        let slice = o * inner + i;
        let g = read_float_at(&go_bytes, dtype, go.1 + slice)?;
        let xv = read_float_at(&x_bytes, dtype, x.1 + gid)?;
        let lv = read_float_at(&lse_bytes, dtype, lse.1 + slice)?;
        let res = if g.is_nan() || xv.is_nan() || lv.is_nan() {
            f32::NAN
        } else if lv.is_infinite() && lv < 0.0 {
            0.0
        } else {
            g * (xv - lv).exp()
        };
        write_float_at(&mut dst, dtype, gid, res)?;
    }
    out.write_from_host_bytes(&dst)
}

fn mock_predicates_extra(
    x_buf: &CudaBuffer,
    x_off: usize,
    total: usize,
    dtype: DType,
    op_code: u32,
    rtol: f32,
    atol: f32,
) -> FireResult<Vec<u8>> {
    let src = x_buf.read_to_host_bytes()?;
    let mut dst = vec![0u8; total];
    if dtype.is_floating_point() {
        for (idx, slot) in dst.iter_mut().enumerate() {
            let v = read_float_at(&src, dtype, x_off + idx)?;
            let res = match op_code {
                0 => v.is_nan(),
                1 => v.is_infinite(),
                _ => {
                    if v.is_nan() || v.is_infinite() {
                        false
                    } else if v == 0.0 {
                        true
                    } else {
                        rtol.is_finite() && v.abs() <= atol
                    }
                }
            };
            *slot = u8::from(res);
        }
    } else if op_code == 6 {
        for (idx, slot) in dst.iter_mut().enumerate() {
            let v = read_int_as_f32(&src, dtype, x_off + idx)?;
            *slot = u8::from(rtol.is_finite() && v.abs() <= atol);
        }
    }
    Ok(dst)
}

impl CudaContext {
    /// 1. Numerically stable axis `logsumexp` forward along `dim`.
    pub fn run_wave12_logsumexp_fwd(
        &self,
        x: TensorView<'_>,
        dim: usize,
        keepdim: bool,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "run_wave12_logsumexp_fwd";
        let mut dtype_code = cuda_float_dtype_code(x.dtype)?;
        let (outer, axis_len, inner) = axis_layout(x.shape, dim, OP)?;
        let (x_buf, x_off_sz) = self.ensure_contiguous_cuda(x, OP, "x")?;
        let total_slices = outer
            .checked_mul(inner)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: outer*inner overflow")))?;
        let out_bytes = checked_elem_bytes(total_slices, x.dtype.byte_size(), OP, "out")?;
        let mut out = self.pool.alloc_uninit(out_bytes)?;
        if total_slices == 0 {
            return Ok(out);
        }

        let grid = grid_1d(total_slices, OP)?;
        let mut x_ptr = x_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut x_off = checked_u64(x_off_sz, OP, "x_off")?;
        let mut outer_u64 = checked_u64(outer, OP, "outer")?;
        let mut axis_u64 = checked_u64(axis_len, OP, "axis_len")?;
        let mut inner_u64 = checked_u64(inner, OP, "inner")?;
        let mut args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut outer_u64),
            arg_ptr(&mut axis_u64),
            arg_ptr(&mut inner_u64),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: All buffers belong to `self.pool` with checked capacities; `axis_len == 0`
        // never dereferences `x_ptr` and writes `-inf`; `args` matches
        // `fire_cuda_wave12_logsumexp_fwd(x, out, x_off, outer, axis_len, inner, dtype_code)` ABI.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_wave12_logsumexp_fwd",
                CUDA_WAVE12_LOGSUMEXP_FWD_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        if is_mock_cuda(self) {
            if axis_len == 0 {
                let mut bytes = vec![0u8; out_bytes];
                for idx in 0..total_slices {
                    write_float_at(&mut bytes, x.dtype, idx, f32::NEG_INFINITY)?;
                }
                out.write_from_host_bytes(&bytes)?;
            } else {
                let hx = cuda_view_to_cpu(x)?;
                let cpu_out = if x.shape.rank() == 0 {
                    let s1 = Shape::new(&[1]);
                    let st1 = Strides::contiguous(&s1);
                    let vx = TensorView {
                        buf: &hx,
                        shape: &s1,
                        strides: &st1,
                        offset: x.offset,
                        dtype: x.dtype,
                    };
                    run_logsumexp(cpu_pool(), vx, 0, keepdim)?
                } else {
                    run_logsumexp(cpu_pool(), rebind_view(x, &hx), dim, keepdim)?
                };
                out.write_from_host_bytes(cpu_out.as_slice())?;
            }
        }
        Ok(out)
    }

    /// 2. Analytical `logsumexp` backward along `dim`.
    pub fn run_wave12_logsumexp_bwd(
        &self,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
        lse: TensorView<'_>,
        dim: usize,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "run_wave12_logsumexp_bwd";
        if grad_out.dtype != x.dtype || lse.dtype != x.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: dtype mismatch grad_out={}, x={}, lse={}",
                grad_out.dtype, x.dtype, lse.dtype
            )));
        }
        let mut dtype_code = cuda_float_dtype_code(x.dtype)?;
        let (outer, axis_len, inner) = axis_layout(x.shape, dim, OP)?;
        validate_reduced_shape_cuda(grad_out.shape, x.shape, dim, "grad_out", OP)?;
        validate_reduced_shape_cuda(lse.shape, x.shape, dim, "lse", OP)?;
        let (go_buf, go_off_sz) = self.ensure_contiguous_cuda(grad_out, OP, "grad_out")?;
        let (x_buf, x_off_sz) = self.ensure_contiguous_cuda(x, OP, "x")?;
        let (lse_buf, lse_off_sz) = self.ensure_contiguous_cuda(lse, OP, "lse")?;

        let total = x.shape.checked_numel()?;
        let out_bytes = checked_elem_bytes(total, x.dtype.byte_size(), OP, "grad_x")?;
        let mut grad_x = self.pool.alloc_uninit(out_bytes)?;
        if total == 0 {
            return Ok(grad_x);
        }

        let grid = grid_1d(total, OP)?;
        let mut go_ptr = go_buf.device_ptr();
        let mut x_ptr = x_buf.device_ptr();
        let mut lse_ptr = lse_buf.device_ptr();
        let mut gx_ptr = grad_x.device_ptr();
        let mut go_off = checked_u64(go_off_sz, OP, "go_off")?;
        let mut x_off = checked_u64(x_off_sz, OP, "x_off")?;
        let mut lse_off = checked_u64(lse_off_sz, OP, "lse_off")?;
        let mut outer_u64 = checked_u64(outer, OP, "outer")?;
        let mut axis_u64 = checked_u64(axis_len, OP, "axis_len")?;
        let mut inner_u64 = checked_u64(inner, OP, "inner")?;
        let mut args = [
            arg_ptr(&mut go_ptr),
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut lse_ptr),
            arg_ptr(&mut gx_ptr),
            arg_ptr(&mut go_off),
            arg_ptr(&mut x_off),
            arg_ptr(&mut lse_off),
            arg_ptr(&mut outer_u64),
            arg_ptr(&mut axis_u64),
            arg_ptr(&mut inner_u64),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: All buffers belong to `self.pool` with checked capacities and `args` matches
        // `fire_cuda_wave12_logsumexp_bwd` ABI exactly.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_wave12_logsumexp_bwd",
                CUDA_WAVE12_LOGSUMEXP_BWD_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        if is_mock_cuda(self) {
            mock_logsumexp_bwd(
                (go_buf.as_buf(), go_off_sz),
                (x_buf.as_buf(), x_off_sz),
                (lse_buf.as_buf(), lse_off_sz),
                (outer, axis_len, inner),
                x.dtype,
                &mut grad_x,
            )?;
        }
        Ok(grad_x)
    }

    /// 3. NaN-propagating `amax` (`is_max = true`) / `amin` (`is_max = false`) forward along `dim`.
    pub fn run_wave12_amax_amin_fwd(
        &self,
        x: TensorView<'_>,
        dim: usize,
        keepdim: bool,
        is_max: bool,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "run_wave12_amax_amin_fwd";
        if x.dtype.is_integer() {
            let _ = keepdim;
            return self.run_int_reduce17(x, dim, if is_max { 2 } else { 3 }, x.dtype);
        }
        let mut dtype_code = cuda_float_dtype_code(x.dtype)?;
        let (outer, axis_len, inner) = axis_layout(x.shape, dim, OP)?;
        if axis_len == 0 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: cannot reduce along zero-sized dimension {dim} of shape {}",
                x.shape
            )));
        }
        let total_slices = outer
            .checked_mul(inner)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: outer*inner overflow")))?;
        let (x_buf, x_off_sz) = self.ensure_contiguous_cuda(x, OP, "x")?;
        if total_slices == 0 {
            return self.pool.alloc_zeroed(0);
        }

        let out_bytes = checked_elem_bytes(total_slices, x.dtype.byte_size(), OP, "out")?;
        let mut out = self.pool.alloc_uninit(out_bytes)?;
        let grid = grid_1d(total_slices, OP)?;
        let mut x_ptr = x_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut x_off = checked_u64(x_off_sz, OP, "x_off")?;
        let mut outer_u64 = checked_u64(outer, OP, "outer")?;
        let mut axis_u64 = checked_u64(axis_len, OP, "axis_len")?;
        let mut inner_u64 = checked_u64(inner, OP, "inner")?;
        let mut is_max_i32 = i32::from(is_max);
        let mut args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut outer_u64),
            arg_ptr(&mut axis_u64),
            arg_ptr(&mut inner_u64),
            arg_ptr(&mut is_max_i32),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: All buffers belong to `self.pool` with checked capacities and `args` matches
        // `fire_cuda_wave12_amax_amin_fwd` ABI exactly.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_wave12_amax_amin_fwd",
                CUDA_WAVE12_AMAX_AMIN_FWD_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        if is_mock_cuda(self) {
            let hx = cuda_view_to_cpu(x)?;
            let cpu_out = if x.shape.rank() == 0 {
                let s1 = Shape::new(&[1]);
                let st1 = Strides::contiguous(&s1);
                let vx = TensorView {
                    buf: &hx,
                    shape: &s1,
                    strides: &st1,
                    offset: x.offset,
                    dtype: x.dtype,
                };
                if is_max {
                    run_amax(cpu_pool(), vx, 0, keepdim)?
                } else {
                    run_amin(cpu_pool(), vx, 0, keepdim)?
                }
            } else if is_max {
                run_amax(cpu_pool(), rebind_view(x, &hx), dim, keepdim)?
            } else {
                run_amin(cpu_pool(), rebind_view(x, &hx), dim, keepdim)?
            };
            out.write_from_host_bytes(cpu_out.as_slice())?;
        }
        Ok(out)
    }

    /// 4. Analytical `amax` / `amin` backward with even tie-splitting along `dim`.
    pub fn run_wave12_amax_amin_bwd(
        &self,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
        y: TensorView<'_>,
        dim: usize,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "run_wave12_amax_amin_bwd";
        if grad_out.dtype != x.dtype || y.dtype != x.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: dtype mismatch grad_out={}, x={}, y={}",
                grad_out.dtype, x.dtype, y.dtype
            )));
        }
        let mut dtype_code = cuda_float_dtype_code(x.dtype)?;
        let (outer, axis_len, inner) = axis_layout(x.shape, dim, OP)?;
        validate_reduced_shape_cuda(grad_out.shape, x.shape, dim, "grad_out", OP)?;
        validate_reduced_shape_cuda(y.shape, x.shape, dim, "y", OP)?;
        if axis_len == 0 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: cannot compute backward along zero-sized dimension {dim} of shape {}",
                x.shape
            )));
        }
        let total_slices = outer
            .checked_mul(inner)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: outer*inner overflow")))?;
        let (go_buf, go_off_sz) = self.ensure_contiguous_cuda(grad_out, OP, "grad_out")?;
        let (x_buf, x_off_sz) = self.ensure_contiguous_cuda(x, OP, "x")?;
        let (y_buf, y_off_sz) = self.ensure_contiguous_cuda(y, OP, "y")?;

        let total = x.shape.checked_numel()?;
        let out_bytes = checked_elem_bytes(total, x.dtype.byte_size(), OP, "grad_x")?;
        let mut grad_x = self.pool.alloc_uninit(out_bytes)?;
        if total == 0 {
            return Ok(grad_x);
        }

        let grid = grid_1d(total_slices, OP)?;
        let mut go_ptr = go_buf.device_ptr();
        let mut x_ptr = x_buf.device_ptr();
        let mut y_ptr = y_buf.device_ptr();
        let mut gx_ptr = grad_x.device_ptr();
        let mut go_off = checked_u64(go_off_sz, OP, "go_off")?;
        let mut x_off = checked_u64(x_off_sz, OP, "x_off")?;
        let mut y_off = checked_u64(y_off_sz, OP, "y_off")?;
        let mut outer_u64 = checked_u64(outer, OP, "outer")?;
        let mut axis_u64 = checked_u64(axis_len, OP, "axis_len")?;
        let mut inner_u64 = checked_u64(inner, OP, "inner")?;
        let mut args = [
            arg_ptr(&mut go_ptr),
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut y_ptr),
            arg_ptr(&mut gx_ptr),
            arg_ptr(&mut go_off),
            arg_ptr(&mut x_off),
            arg_ptr(&mut y_off),
            arg_ptr(&mut outer_u64),
            arg_ptr(&mut axis_u64),
            arg_ptr(&mut inner_u64),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: All buffers belong to `self.pool` with checked capacities and `args` matches
        // `fire_cuda_wave12_amax_amin_bwd` ABI exactly.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_wave12_amax_amin_bwd",
                CUDA_WAVE12_AMAX_AMIN_BWD_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        if is_mock_cuda(self) {
            let h_go = cuda_buf_to_cpu_storage(go_buf.as_buf())?;
            let h_x = cuda_buf_to_cpu_storage(x_buf.as_buf())?;
            let h_y = cuda_buf_to_cpu_storage(y_buf.as_buf())?;
            let x_shape = if x.shape.rank() == 0 {
                Shape::new(&[1])
            } else {
                x.shape.clone()
            };
            let x_st = Strides::contiguous(&x_shape);
            let red_shape = reduce_output_shape(&x_shape, dim, false)?;
            let red_st = Strides::contiguous(&red_shape);
            let v_go = TensorView {
                buf: &h_go,
                shape: &red_shape,
                strides: &red_st,
                offset: go_off_sz,
                dtype: grad_out.dtype,
            };
            let v_x = TensorView {
                buf: &h_x,
                shape: &x_shape,
                strides: &x_st,
                offset: x_off_sz,
                dtype: x.dtype,
            };
            let v_y = TensorView {
                buf: &h_y,
                shape: &red_shape,
                strides: &red_st,
                offset: y_off_sz,
                dtype: y.dtype,
            };
            let cpu_out = run_amax_amin_backward(cpu_pool(), v_go, v_x, v_y, dim)?;
            grad_x.write_from_host_bytes(cpu_out.as_slice())?;
        }
        Ok(grad_x)
    }

    /// 5. NaN-ignoring axis reduction (`is_mean = false` -> `nansum`, `is_mean = true` -> `nanmean`).
    pub fn run_wave12_nan_reduce(
        &self,
        x: TensorView<'_>,
        dim: usize,
        is_mean: bool,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "run_wave12_nan_reduce";
        if !is_mean && x.dtype.is_integer() {
            return self.run_int_reduce17(x, dim, 0, x.dtype);
        }
        let mut dtype_code = cuda_float_dtype_code(x.dtype)?;
        let (outer, axis_len, inner) = axis_layout(x.shape, dim, OP)?;
        let total_slices = outer
            .checked_mul(inner)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: outer*inner overflow")))?;
        let (x_buf, x_off_sz) = self.ensure_contiguous_cuda(x, OP, "x")?;
        let out_bytes = checked_elem_bytes(total_slices, x.dtype.byte_size(), OP, "out")?;
        let mut out = self.pool.alloc_uninit(out_bytes)?;
        if total_slices == 0 {
            return Ok(out);
        }

        let grid = grid_1d(total_slices, OP)?;
        let mut x_ptr = x_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut x_off = checked_u64(x_off_sz, OP, "x_off")?;
        let mut outer_u64 = checked_u64(outer, OP, "outer")?;
        let mut axis_u64 = checked_u64(axis_len, OP, "axis_len")?;
        let mut inner_u64 = checked_u64(inner, OP, "inner")?;
        let mut is_mean_i32 = i32::from(is_mean);
        let mut args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut outer_u64),
            arg_ptr(&mut axis_u64),
            arg_ptr(&mut inner_u64),
            arg_ptr(&mut is_mean_i32),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: All buffers belong to `self.pool` with checked capacities; `axis_len == 0`
        // never dereferences `x_ptr`; `args` matches `fire_cuda_wave12_nan_reduce` ABI exactly.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_wave12_nan_reduce",
                CUDA_WAVE12_NAN_REDUCE_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        if is_mock_cuda(self) {
            let hx = cuda_view_to_cpu(x)?;
            let (_, cpu_out) =
                run_nan_reduce_dim(cpu_pool(), rebind_view(x, &hx), dim, false, is_mean)?;
            out.write_from_host_bytes(cpu_out.as_slice())?;
        }
        Ok(out)
    }

    /// 6. Axis product forward along `dim` (`K == 0` outputs `1.0f`).
    pub fn run_wave12_prod_fwd(
        &self,
        x: TensorView<'_>,
        dim: usize,
        keepdim: bool,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "run_wave12_prod_fwd";
        if x.dtype.is_integer() {
            let _ = keepdim;
            return self.run_int_reduce17(x, dim, 1, x.dtype);
        }
        let mut dtype_code = cuda_float_dtype_code(x.dtype)?;
        let (outer, axis_len, inner) = axis_layout(x.shape, dim, OP)?;
        let total_slices = outer
            .checked_mul(inner)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: outer*inner overflow")))?;
        let (x_buf, x_off_sz) = self.ensure_contiguous_cuda(x, OP, "x")?;
        let out_bytes = checked_elem_bytes(total_slices, x.dtype.byte_size(), OP, "out")?;
        let mut out = self.pool.alloc_uninit(out_bytes)?;
        if total_slices == 0 {
            return Ok(out);
        }

        let grid = grid_1d(total_slices, OP)?;
        let mut x_ptr = x_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut x_off = checked_u64(x_off_sz, OP, "x_off")?;
        let mut outer_u64 = checked_u64(outer, OP, "outer")?;
        let mut axis_u64 = checked_u64(axis_len, OP, "axis_len")?;
        let mut inner_u64 = checked_u64(inner, OP, "inner")?;
        let mut args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut outer_u64),
            arg_ptr(&mut axis_u64),
            arg_ptr(&mut inner_u64),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: All buffers belong to `self.pool` with checked capacities; `axis_len == 0`
        // never dereferences `x_ptr` and writes `1.0f`; `args` matches `fire_cuda_wave12_prod_fwd`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_wave12_prod_fwd",
                CUDA_WAVE12_PROD_FWD_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        if is_mock_cuda(self) {
            let hx = cuda_view_to_cpu(x)?;
            let cpu_out = if x.shape.rank() == 0 {
                let s1 = Shape::new(&[1]);
                let st1 = Strides::contiguous(&s1);
                let vx = TensorView {
                    buf: &hx,
                    shape: &s1,
                    strides: &st1,
                    offset: x.offset,
                    dtype: x.dtype,
                };
                run_prod(cpu_pool(), vx, 0, keepdim)?
            } else {
                run_prod(cpu_pool(), rebind_view(x, &hx), dim, keepdim)?
            };
            out.write_from_host_bytes(cpu_out.as_slice())?;
        }
        Ok(out)
    }

    /// 7. Zero-safe axis product backward along `dim` (exact for 0, 1, and >= 2 zeros).
    pub fn run_wave12_prod_bwd(
        &self,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
        dim: usize,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "run_wave12_prod_bwd";
        if grad_out.dtype != x.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: grad_out dtype {} does not match x dtype {}",
                grad_out.dtype, x.dtype
            )));
        }
        let mut dtype_code = cuda_float_dtype_code(x.dtype)?;
        let (outer, axis_len, inner) = axis_layout(x.shape, dim, OP)?;
        validate_reduced_shape_cuda(grad_out.shape, x.shape, dim, "grad_out", OP)?;
        let total_slices = outer
            .checked_mul(inner)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: outer*inner overflow")))?;
        let (go_buf, go_off_sz) = self.ensure_contiguous_cuda(grad_out, OP, "grad_out")?;
        let (x_buf, x_off_sz) = self.ensure_contiguous_cuda(x, OP, "x")?;

        let total = x.shape.checked_numel()?;
        let out_bytes = checked_elem_bytes(total, x.dtype.byte_size(), OP, "grad_x")?;
        let mut grad_x = self.pool.alloc_uninit(out_bytes)?;
        if total == 0 {
            return Ok(grad_x);
        }

        let grid = grid_1d(total_slices, OP)?;
        let mut go_ptr = go_buf.device_ptr();
        let mut x_ptr = x_buf.device_ptr();
        let mut gx_ptr = grad_x.device_ptr();
        let mut go_off = checked_u64(go_off_sz, OP, "go_off")?;
        let mut x_off = checked_u64(x_off_sz, OP, "x_off")?;
        let mut outer_u64 = checked_u64(outer, OP, "outer")?;
        let mut axis_u64 = checked_u64(axis_len, OP, "axis_len")?;
        let mut inner_u64 = checked_u64(inner, OP, "inner")?;
        let mut args = [
            arg_ptr(&mut go_ptr),
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut gx_ptr),
            arg_ptr(&mut go_off),
            arg_ptr(&mut x_off),
            arg_ptr(&mut outer_u64),
            arg_ptr(&mut axis_u64),
            arg_ptr(&mut inner_u64),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: All buffers belong to `self.pool` with checked capacities and `args` matches
        // `fire_cuda_wave12_prod_bwd` ABI exactly.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_wave12_prod_bwd",
                CUDA_WAVE12_PROD_BWD_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        if is_mock_cuda(self) {
            let h_go = cuda_buf_to_cpu_storage(go_buf.as_buf())?;
            let h_x = cuda_buf_to_cpu_storage(x_buf.as_buf())?;
            let x_shape = if x.shape.rank() == 0 {
                Shape::new(&[1])
            } else {
                x.shape.clone()
            };
            let x_st = Strides::contiguous(&x_shape);
            let red_shape = reduce_output_shape(&x_shape, dim, false)?;
            let red_st = Strides::contiguous(&red_shape);
            let v_go = TensorView {
                buf: &h_go,
                shape: &red_shape,
                strides: &red_st,
                offset: go_off_sz,
                dtype: grad_out.dtype,
            };
            let v_x = TensorView {
                buf: &h_x,
                shape: &x_shape,
                strides: &x_st,
                offset: x_off_sz,
                dtype: x.dtype,
            };
            let cpu_out = run_prod_backward(cpu_pool(), v_go, v_x, dim)?;
            grad_x.write_from_host_bytes(cpu_out.as_slice())?;
        }
        Ok(grad_x)
    }

    /// 8. Fused ternary `addcmul` (`is_div = false`) / `addcdiv` (`is_div = true`) with broadcasting.
    pub fn run_wave12_addcmul_addcdiv(
        &self,
        input: TensorView<'_>,
        t1: TensorView<'_>,
        t2: TensorView<'_>,
        value: f64,
        is_div: bool,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "run_wave12_addcmul_addcdiv";
        if input.dtype != t1.dtype || input.dtype != t2.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: dtype mismatch input={}, t1={}, t2={}",
                input.dtype, t1.dtype, t2.dtype
            )));
        }
        let mut dtype_code = cuda_float_dtype_code(input.dtype)?;
        let s01 = Shape::broadcast(input.shape, t1.shape)?;
        let out_shape = Shape::broadcast(&s01, t2.shape)?;
        let total = out_shape.checked_numel()?;
        let out_bytes = checked_elem_bytes(total, input.dtype.byte_size(), OP, "out")?;

        let same_shape =
            input.shape == &out_shape && t1.shape == &out_shape && t2.shape == &out_shape;

        let (in_ref, in_off_sz, t1_ref, t1_off_sz, t2_ref, t2_off_sz, meta_buf, mut rank_u32) =
            if same_shape {
                let (b_in, o_in) = self.ensure_contiguous_cuda(input, OP, "input")?;
                let (b_t1, o_t1) = self.ensure_contiguous_cuda(t1, OP, "t1")?;
                let (b_t2, o_t2) = self.ensure_contiguous_cuda(t2, OP, "t2")?;
                (b_in, o_in, b_t1, o_t1, b_t2, o_t2, None, 0u32)
            } else {
                let b_in = self.require_cuda_buf(&input, OP, "input")?;
                let b_t1 = self.require_cuda_buf(&t1, OP, "t1")?;
                let b_t2 = self.require_cuda_buf(&t2, OP, "t2")?;
                validate_strided_cuda_bounds(b_in, &input, OP, "input")?;
                validate_strided_cuda_bounds(b_t1, &t1, OP, "t1")?;
                validate_strided_cuda_bounds(b_t2, &t2, OP, "t2")?;

                let st_in = input.strides.expand(input.shape, &out_shape)?;
                let st_t1 = t1.strides.expand(t1.shape, &out_shape)?;
                let st_t2 = t2.strides.expand(t2.shape, &out_shape)?;
                let rank = out_shape.rank();
                let mut meta = Vec::with_capacity(rank.saturating_mul(4));
                for &d in out_shape.dims() {
                    meta.push(checked_u64(d, OP, "out_dim")?);
                }
                for &s in st_in.as_slice() {
                    meta.push(checked_u64(s, OP, "in_stride")?);
                }
                for &s in st_t1.as_slice() {
                    meta.push(checked_u64(s, OP, "t1_stride")?);
                }
                for &s in st_t2.as_slice() {
                    meta.push(checked_u64(s, OP, "t2_stride")?);
                }
                let meta_dev = self.pool.alloc_from_bytes(&u64_slice_to_le_bytes(&meta))?;
                (
                    CudaBufRef::Borrowed(b_in),
                    input.offset,
                    CudaBufRef::Borrowed(b_t1),
                    t1.offset,
                    CudaBufRef::Borrowed(b_t2),
                    t2.offset,
                    Some(meta_dev),
                    checked_u32(rank, OP, "rank")?,
                )
            };

        let mut out = self.pool.alloc_uninit(out_bytes)?;
        if total == 0 {
            return Ok(out);
        }

        let grid = grid_1d(total, OP)?;
        let mut in_ptr = in_ref.device_ptr();
        let mut t1_ptr = t1_ref.device_ptr();
        let mut t2_ptr = t2_ref.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut meta_ptr = meta_buf.as_ref().map_or(0u64, CudaBuffer::device_ptr);
        let mut in_off = checked_u64(in_off_sz, OP, "in_off")?;
        let mut t1_off = checked_u64(t1_off_sz, OP, "t1_off")?;
        let mut t2_off = checked_u64(t2_off_sz, OP, "t2_off")?;
        let mut n_u64 = checked_u64(total, OP, "n")?;
        let mut op_code = u32::from(is_div);
        let mut val_f32 = value as f32;
        let mut args = [
            arg_ptr(&mut in_ptr),
            arg_ptr(&mut t1_ptr),
            arg_ptr(&mut t2_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut meta_ptr),
            arg_ptr(&mut in_off),
            arg_ptr(&mut t1_off),
            arg_ptr(&mut t2_off),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut rank_u32),
            arg_ptr(&mut op_code),
            arg_ptr(&mut val_f32),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: All buffers belong to `self.pool` with checked capacities; `meta_ptr` is only
        // read when `rank > 0`; `args` matches `fire_cuda_wave12_binary_fused` ABI exactly.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_wave12_binary_fused",
                CUDA_WAVE12_BINARY_FUSED_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        if is_mock_cuda(self) {
            let h_in = cuda_view_to_cpu(input)?;
            let h_t1 = cuda_view_to_cpu(t1)?;
            let h_t2 = cuda_view_to_cpu(t2)?;
            let st_in = input.strides.expand(input.shape, &out_shape)?;
            let st_t1 = t1.strides.expand(t1.shape, &out_shape)?;
            let st_t2 = t2.strides.expand(t2.shape, &out_shape)?;
            let v_in = TensorView {
                buf: &h_in,
                shape: &out_shape,
                strides: &st_in,
                offset: input.offset,
                dtype: input.dtype,
            };
            let v_t1 = TensorView {
                buf: &h_t1,
                shape: &out_shape,
                strides: &st_t1,
                offset: t1.offset,
                dtype: t1.dtype,
            };
            let v_t2 = TensorView {
                buf: &h_t2,
                shape: &out_shape,
                strides: &st_t2,
                offset: t2.offset,
                dtype: t2.dtype,
            };
            let cpu_out = if is_div {
                run_addcdiv(cpu_pool(), v_in, v_t1, v_t2, value)?
            } else {
                run_addcmul(cpu_pool(), v_in, v_t1, v_t2, value)?
            };
            out.write_from_host_bytes(cpu_out.as_slice())?;
        }
        Ok(out)
    }

    /// 9. Elementwise predicates (`0=isnan, 1=isinf, 2=isfinite, 3=isposinf, 4=isneginf,
    ///    5=nan_to_num, 6=isclose`).
    pub fn run_wave12_predicates(
        &self,
        x: TensorView<'_>,
        op_code: u32,
        nan: f64,
        posinf: f64,
        neginf: f64,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "run_wave12_predicates";
        if op_code > 6 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: invalid op_code {op_code} (expected 0..=6)"
            )));
        }
        if matches!(
            x.dtype,
            DType::I16 | DType::U16 | DType::U32 | DType::U64 | DType::F64
        ) {
            let (x_buf, x_off_sz) = self.ensure_contiguous_cuda(x, OP, "x")?;
            let total = x.shape.checked_numel()?;
            let out_elem_bytes = if op_code == 5 {
                x.dtype.byte_size()
            } else {
                DType::Bool.byte_size()
            };
            let out_bytes = checked_elem_bytes(total, out_elem_bytes, OP, "out")?;
            let out = self.pool.alloc_uninit(out_bytes)?;
            if total == 0 {
                return Ok(out);
            }
            let grid = grid_1d(total, OP)?;
            let mut x_ptr = x_buf.device_ptr();
            let mut y_ptr = 0u64;
            let mut out_ptr = out.device_ptr();
            let mut x_off = checked_u64(x_off_sz, OP, "x_off")?;
            let mut y_off = 0u64;
            let mut n_u64 = checked_u64(total, OP, "n")?;
            let mut op_u32 = op_code;
            let mut p0 = nan;
            let mut p1 = posinf;
            let mut p2 = neginf;
            let mut dt17 = cuda_wave13_dtype17_code(x.dtype);
            let mut args = [
                arg_ptr(&mut x_ptr),
                arg_ptr(&mut y_ptr),
                arg_ptr(&mut out_ptr),
                arg_ptr(&mut x_off),
                arg_ptr(&mut y_off),
                arg_ptr(&mut n_u64),
                arg_ptr(&mut op_u32),
                arg_ptr(&mut p0),
                arg_ptr(&mut p1),
                arg_ptr(&mut p2),
                arg_ptr(&mut dt17),
            ];
            // SAFETY: Buffers belong to `self.pool` with checked capacities; null `y_ptr` is
            // guarded in-kernel before dereference; `args` matches `int17_pred_kernel` ABI in
            // `CUDA_WAVE13_RENORM_LP_SRC` (mock CUDA simulates `int17_pred_kernel` natively).
            unsafe {
                self.launch_cached_kernel(
                    "int17_pred_kernel",
                    CUDA_WAVE13_RENORM_LP_SRC,
                    &[],
                    grid,
                    [BLOCK_1D, 1, 1],
                    0,
                    &mut args,
                )?;
            }
            return Ok(out);
        }
        let mut dtype_code = wave12_pred_dtype_code(x.dtype, OP)?;
        let (x_buf, x_off_sz) = self.ensure_contiguous_cuda(x, OP, "x")?;
        let total = x.shape.checked_numel()?;
        let out_elem_bytes = if op_code == 5 {
            x.dtype.byte_size()
        } else {
            DType::Bool.byte_size()
        };
        let out_bytes = checked_elem_bytes(total, out_elem_bytes, OP, "out")?;
        let mut out = self.pool.alloc_uninit(out_bytes)?;
        if total == 0 {
            return Ok(out);
        }

        let grid = grid_1d(total, OP)?;
        let mut x_ptr = x_buf.device_ptr();
        let mut y_ptr = 0u64;
        let mut out_ptr = out.device_ptr();
        let mut x_off = checked_u64(x_off_sz, OP, "x_off")?;
        let mut y_off = 0u64;
        let mut n_u64 = checked_u64(total, OP, "n")?;
        let mut op_u32 = op_code;
        let mut p0 = nan as f32;
        let mut p1 = posinf as f32;
        let mut p2 = neginf as f32;
        let mut args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut y_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut y_off),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut op_u32),
            arg_ptr(&mut p0),
            arg_ptr(&mut p1),
            arg_ptr(&mut p2),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: Buffers belong to `self.pool` with checked capacities; null `y_ptr` is guarded
        // in-kernel before dereference; `args` matches `fire_cuda_wave12_unary_pred` ABI exactly.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_wave12_unary_pred",
                CUDA_WAVE12_UNARY_PRED_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        if is_mock_cuda(self) {
            match op_code {
                2..=4 => {
                    let pred_op = match op_code {
                        2 => DropinPredOp::IsFinite,
                        3 => DropinPredOp::IsPosInf,
                        _ => DropinPredOp::IsNegInf,
                    };
                    let hx = cuda_view_to_cpu(x)?;
                    let cpu_out = run_dropin_pred(cpu_pool(), pred_op, rebind_view(x, &hx))?;
                    out.write_from_host_bytes(cpu_out.as_slice())?;
                }
                5 => {
                    let hx = cuda_view_to_cpu(x)?;
                    let cpu_out =
                        run_nan_to_num(cpu_pool(), rebind_view(x, &hx), nan, posinf, neginf)?;
                    out.write_from_host_bytes(cpu_out.as_slice())?;
                }
                _ => {
                    let bytes = mock_predicates_extra(
                        x_buf.as_buf(),
                        x_off_sz,
                        total,
                        x.dtype,
                        op_code,
                        nan as f32,
                        posinf as f32,
                    )?;
                    out.write_from_host_bytes(&bytes)?;
                }
            }
        }
        Ok(out)
    }
}
