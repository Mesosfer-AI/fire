//! ROCm runtime dispatch for predicates, fused binary ops, logsumexp, amax/amin,
//! nan-reductions, prod, scatter-reduce, segment-reduce, and order statistics.

use std::ffi::c_void;
use std::ptr;

use fire_types::{DType, FireError, FireResult, Shape, Strides};

use super::reduce_sim as mock_sim;
use super::{
    checked_bytes, checked_grid_1d, checked_u32, checked_u64, ensure_contiguous_rocm, index_is_i64,
    is_mock_rocm, pack_u64_slice_bytes, read_device_err_flag, require_rocm_view,
    validate_dim_and_layout, BLOCK_1D,
};
use crate::cpu::{read_float_at, write_float_at};
use crate::rocm::driver::HipDevicePtr;
use crate::rocm::kernels::rocm_float_dtype_code;
use crate::rocm::kernels_reduce_scatter::{
    HIP_WAVE12_AMAX_AMIN_BWD_SRC, HIP_WAVE12_AMAX_AMIN_FWD_SRC, HIP_WAVE12_BINARY_FUSED_SRC,
    HIP_WAVE12_LOGSUMEXP_BWD_SRC, HIP_WAVE12_LOGSUMEXP_FWD_SRC, HIP_WAVE12_NAN_REDUCE_SRC,
    HIP_WAVE12_ORDER_STATS_SRC, HIP_WAVE12_PROD_BWD_SRC, HIP_WAVE12_PROD_FWD_SRC,
    HIP_WAVE12_SCATTER_REDUCE_BWD_SRC, HIP_WAVE12_SCATTER_REDUCE_FWD_SRC,
    HIP_WAVE12_SEGMENT_REDUCE_BWD_SRC, HIP_WAVE12_SEGMENT_REDUCE_FWD_SRC,
    HIP_WAVE12_UNARY_PRED_SRC,
};
use crate::rocm::pool::RocmBuffer;
use crate::rocm::RocmContext;
use crate::{StorageBuffer, TensorView};

#[inline]
fn is_wave13_ext_int(dtype: DType) -> bool {
    matches!(dtype, DType::I16 | DType::U16 | DType::U32 | DType::U64)
}

fn xor_u64_msb(ctx: &RocmContext, src: &RocmBuffer, n: usize) -> FireResult<RocmBuffer> {
    if n == 0 {
        return ctx.alloc_zeroed(0);
    }
    let mask_bytes: Vec<u8> = std::iter::repeat_n(0x8000_0000_0000_0000u64.to_le_bytes(), n)
        .flatten()
        .collect();
    let mask = ctx.alloc_from_bytes(&mask_bytes)?;
    let mut out = ctx.alloc_zeroed(checked_bytes(n, 8, "xor_u64_msb")?)?;
    ctx.launch_bitwise_int(
        src,
        Some(&mask),
        &mut out,
        n,
        crate::rocm::ops_dispatch::RocmBitwiseOp::Xor,
        DType::I64,
    )?;
    Ok(out)
}

fn narrow_i64_buf(
    ctx: &RocmContext,
    buf: RocmBuffer,
    numel: usize,
    dst_dtype: DType,
) -> FireResult<RocmBuffer> {
    let shape = Shape::new(&[numel]);
    let strides = Strides::contiguous(&shape);
    let storage = StorageBuffer::Rocm(buf);
    let view = TensorView {
        buf: &storage,
        shape: &shape,
        strides: &strides,
        offset: 0,
        dtype: DType::I64,
    };
    ctx.run_cast_dtype(view, dst_dtype)
}

#[inline]
fn wave12_scalar_dtype_code(dtype: DType) -> FireResult<i32> {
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

fn check_device_err_flag(flag_buf: &RocmBuffer, op: &str) -> FireResult<()> {
    let code = read_device_err_flag(flag_buf)?;
    if code != 0 {
        return Err(FireError::OutOfBounds(format!(
            "{op}: index out of bounds (device error flag {code})"
        )));
    }
    Ok(())
}

fn check_segment_err_flag(flag_buf: &RocmBuffer, op: &str) -> FireResult<()> {
    let code = read_device_err_flag(flag_buf)?;
    if code != 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op}: invalid segment lengths (negative or sum != axis_len, device error flag {code})"
        )));
    }
    Ok(())
}

fn validate_segment_lengths_rocm(
    l_buf: &RocmBuffer,
    l_off: usize,
    num_segs: usize,
    axis_len: usize,
    len_dtype: DType,
    op: &str,
) -> FireResult<()> {
    if num_segs == 0 {
        if axis_len != 0 {
            return Err(FireError::InvalidArgument(format!(
                "{op}: sum of lengths (0) must equal axis_len ({axis_len})"
            )));
        }
        return Ok(());
    }
    let lb = l_buf.read_to_host_bytes()?;
    let es = len_dtype.byte_size();
    let mut sum = 0usize;
    for s in 0..num_segs {
        let idx = l_off
            .checked_add(s)
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: lengths index overflow")))?;
        let start = idx
            .checked_mul(es)
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: lengths byte offset overflow")))?;
        let end = start
            .checked_add(es)
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: lengths byte end overflow")))?;
        let sl = lb.get(start..end).ok_or_else(|| {
            FireError::OutOfBounds(format!(
                "{op}: lengths element {s} ({start}..{end}) out of bounds for {} bytes",
                lb.len()
            ))
        })?;
        let raw = match len_dtype {
            DType::I32 => i64::from(i32::from_le_bytes([sl[0], sl[1], sl[2], sl[3]])),
            DType::I64 => {
                i64::from_le_bytes([sl[0], sl[1], sl[2], sl[3], sl[4], sl[5], sl[6], sl[7]])
            }
            other => {
                return Err(FireError::DTypeMismatch(format!(
                    "{op}: lengths must have dtype I32 or I64, got {other}"
                )));
            }
        };
        if raw < 0 {
            return Err(FireError::InvalidArgument(format!(
                "{op}: segment length {raw} at index {s} must be non-negative"
            )));
        }
        let len = usize::try_from(raw).map_err(|_| {
            FireError::InvalidArgument(format!(
                "{op}: segment length {raw} at index {s} overflows usize"
            ))
        })?;
        sum = sum.checked_add(len).ok_or_else(|| {
            FireError::InvalidArgument(format!("{op}: sum of lengths overflows usize"))
        })?;
    }
    if sum != axis_len {
        return Err(FireError::InvalidArgument(format!(
            "{op}: sum of lengths ({sum}) must equal axis_len ({axis_len})"
        )));
    }
    Ok(())
}

fn validate_scatter_views(
    dst: &TensorView<'_>,
    dim: usize,
    index: &TensorView<'_>,
    src: &TensorView<'_>,
    mode: u32,
    op: &str,
) -> FireResult<()> {
    if mode > 4 {
        return Err(FireError::InvalidArgument(format!(
            "{op}: invalid scatter_reduce mode {mode} (expected 0..=4)"
        )));
    }
    let _ = index_is_i64(index.dtype, op, "index")?;
    if dst.dtype != src.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: dst dtype {} does not match src dtype {}",
            dst.dtype, src.dtype
        )));
    }
    let rank = dst.shape.rank();
    if rank == 0 {
        if dim != 0 {
            return Err(FireError::InvalidArgument(format!(
                "{op}: dim {dim} out of range for 0-D scalar"
            )));
        }
        if index.shape.rank() != 0 || src.shape.rank() != 0 {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: 0-D dst requires 0-D index and src, got {} and {}",
                index.shape, src.shape
            )));
        }
        return Ok(());
    }
    if dim >= rank {
        return Err(FireError::InvalidArgument(format!(
            "{op}: dim {dim} out of range for shape {}",
            dst.shape
        )));
    }
    if index.shape.rank() != rank || src.shape.rank() != rank {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: rank mismatch dst={}, index={}, src={}",
            dst.shape, index.shape, src.shape
        )));
    }
    if index.shape.checked_numel()? == 0 {
        return Ok(());
    }
    let d_dims = dst.shape.dims();
    let i_dims = index.shape.dims();
    let s_dims = src.shape.dims();
    for d in 0..rank {
        if d != dim && i_dims[d] > d_dims[d] {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: index shape {} exceeds dst shape {} at dim {d}",
                index.shape, dst.shape
            )));
        }
        if i_dims[d] > s_dims[d] {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: index shape {} exceeds src shape {} at dim {d}",
                index.shape, src.shape
            )));
        }
    }
    Ok(())
}

fn build_scatter_meta_bytes(
    dst_shape: &Shape,
    idx_shape: &Shape,
    src_shape: &Shape,
    op: &str,
) -> FireResult<Vec<u8>> {
    let rank = dst_shape.rank();
    if rank == 0 {
        return Ok(pack_u64_slice_bytes(&[1u64]));
    }
    let dst_s = Strides::contiguous(dst_shape);
    let idx_s = Strides::contiguous(idx_shape);
    let src_s = Strides::contiguous(src_shape);
    let mut meta = Vec::with_capacity(rank * 5);
    for &d in dst_shape.dims() {
        meta.push(checked_u64(d, op, "dst_dim")?);
    }
    for &d in idx_shape.dims() {
        meta.push(checked_u64(d, op, "idx_dim")?);
    }
    for &s in dst_s.as_slice() {
        meta.push(checked_u64(s, op, "dst_stride")?);
    }
    for &s in idx_s.as_slice() {
        meta.push(checked_u64(s, op, "idx_stride")?);
    }
    for &s in src_s.as_slice() {
        meta.push(checked_u64(s, op, "src_stride")?);
    }
    Ok(pack_u64_slice_bytes(&meta))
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

    /// 10. Launches disjoint-slice `fire_hip_wave12_scatter_reduce_fwd`.
    pub fn run_wave12_scatter_reduce_fwd(
        &self,
        dst: TensorView<'_>,
        dim: usize,
        index: TensorView<'_>,
        src: TensorView<'_>,
        mode: u32,
        include_self: bool,
    ) -> FireResult<RocmBuffer> {
        self.run_wave12_scatter_reduce_fwd_impl(dst, dim, index, src, mode, include_self, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_wave12_scatter_reduce_fwd_impl(
        &self,
        dst: TensorView<'_>,
        dim: usize,
        index: TensorView<'_>,
        src: TensorView<'_>,
        mode: u32,
        include_self: bool,
        unsigned_u64_div: bool,
    ) -> FireResult<RocmBuffer> {
        const OP: &str = "RocmContext::run_wave12_scatter_reduce_fwd";
        validate_scatter_views(&dst, dim, &index, &src, mode, OP)?;
        if is_wave13_ext_int(dst.dtype) {
            let dst_numel = dst.shape.checked_numel()?;
            let src_numel = src.shape.checked_numel()?;
            let dst_strides = Strides::contiguous(dst.shape);
            let src_strides = Strides::contiguous(src.shape);
            let (dst_i64, src_i64, flip_msb) = if dst.dtype == DType::U64 {
                let dc = self.run_contiguous_copy(dst)?;
                let sc = self.run_contiguous_copy(src)?;
                if mode == 3 || mode == 4 {
                    (
                        xor_u64_msb(self, &dc, dst_numel)?,
                        xor_u64_msb(self, &sc, src_numel)?,
                        true,
                    )
                } else {
                    (dc, sc, false)
                }
            } else {
                (
                    self.run_cast_dtype(dst, DType::I64)?,
                    self.run_cast_dtype(src, DType::I64)?,
                    false,
                )
            };
            let dst_st = StorageBuffer::Rocm(dst_i64);
            let src_st = StorageBuffer::Rocm(src_i64);
            let out_i64 = self.run_wave12_scatter_reduce_fwd_impl(
                TensorView {
                    buf: &dst_st,
                    shape: dst.shape,
                    strides: &dst_strides,
                    offset: 0,
                    dtype: DType::I64,
                },
                dim,
                index,
                TensorView {
                    buf: &src_st,
                    shape: src.shape,
                    strides: &src_strides,
                    offset: 0,
                    dtype: DType::I64,
                },
                mode,
                include_self,
                dst.dtype == DType::U64 && mode == 2,
            )?;
            return if dst.dtype == DType::U64 {
                if flip_msb {
                    xor_u64_msb(self, &out_i64, dst_numel)
                } else {
                    Ok(out_i64)
                }
            } else {
                narrow_i64_buf(self, out_i64, dst_numel, dst.dtype)
            };
        }
        let mut dtype_code = wave12_scalar_dtype_code(dst.dtype)?;
        let mut idx_i64 = index_is_i64(index.dtype, OP, "index")?;
        let (dst_buf, dst_off_sz) = ensure_contiguous_rocm(self, &dst, OP, "dst")?;
        let (idx_buf, idx_off_sz) = ensure_contiguous_rocm(self, &index, OP, "index")?;
        let (src_buf, src_off_sz) = ensure_contiguous_rocm(self, &src, OP, "src")?;

        let dst_numel = dst.shape.checked_numel()?;
        let idx_numel = index.shape.checked_numel()?;
        let dst_dim_len = if dst.shape.rank() == 0 {
            1
        } else {
            dst.shape.dims()[dim]
        };
        if dst_dim_len == 0 && idx_numel > 0 {
            return Err(FireError::OutOfBounds(format!(
                "{OP}: non-empty index cannot scatter into zero-sized dimension {dim}"
            )));
        }
        let out_bytes = checked_bytes(dst_numel, dst.dtype.byte_size(), OP)?;
        let out = self.alloc_zeroed(out_bytes)?;
        if dst_numel == 0 {
            return Ok(out);
        }
        if idx_numel == 0 {
            if dst_off_sz == 0 && dst_buf.as_buf().len() >= out_bytes {
                self.pool
                    .copy_dtod(out.device_ptr(), dst_buf.device_ptr(), out_bytes)?;
            } else {
                let start = checked_bytes(dst_off_sz, dst.dtype.byte_size(), OP)?;
                let end = start
                    .checked_add(out_bytes)
                    .ok_or_else(|| FireError::OutOfBounds(format!("{OP}: dst slice overflow")))?;
                let bytes = dst_buf.as_buf().read_to_host_bytes()?;
                let slice = bytes.get(start..end).ok_or_else(|| {
                    FireError::OutOfBounds(format!(
                        "{OP}: dst slice {start}..{end} out of bounds for {} bytes",
                        bytes.len()
                    ))
                })?;
                out.write_from_host_bytes(slice)?;
            }
            return Ok(out);
        }

        let (outer, _axis, inner) = validate_dim_and_layout(dst.shape, dim, OP)?;
        let slices_dst = outer
            .checked_mul(inner)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: slices_dst overflow")))?;
        if slices_dst == 0 {
            return Ok(out);
        }

        let acc_f32 = self.alloc_zeroed(checked_bytes(dst_numel, 4, OP)?)?;
        let acc_i64 = self.alloc_zeroed(checked_bytes(dst_numel, 8, OP)?)?;
        let counts = self.alloc_zeroed(checked_bytes(dst_numel, 4, OP)?)?;
        let oob_flag = self.alloc_zeroed(4)?;
        let meta_bytes = build_scatter_meta_bytes(dst.shape, index.shape, src.shape, OP)?;
        let meta_buf = self.alloc_from_bytes(&meta_bytes)?;

        let mut dst_ptr = dst_buf.device_ptr();
        let mut idx_ptr = idx_buf.device_ptr();
        let mut src_ptr = src_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut acc_f_ptr = acc_f32.device_ptr();
        let mut acc_i_ptr = acc_i64.device_ptr();
        let mut cnt_ptr = counts.device_ptr();
        let mut oob_ptr = oob_flag.device_ptr();
        let mut meta_ptr = meta_buf.device_ptr();
        let mut dst_off = checked_u64(dst_off_sz, OP, "dst_offset")?;
        let mut idx_off = checked_u64(idx_off_sz, OP, "idx_offset")?;
        let mut src_off = checked_u64(src_off_sz, OP, "src_offset")?;
        let mut slices_u64 = checked_u64(slices_dst, OP, "slices_dst")?;
        let mut rank_u32 = checked_u32(dst.shape.rank(), OP, "rank")?;
        let mut dim_u32 = checked_u32(dim, OP, "dim")?;
        let mut mode_u32 = mode;
        let mut inc_u32 = u32::from(include_self);
        let mut unsigned_div = i32::from(unsigned_u64_div);
        let grid_x = checked_grid_1d(slices_dst, OP)?;

        let mut args: [*mut c_void; 20] = [
            (&mut dst_ptr as *mut HipDevicePtr).cast(),
            (&mut idx_ptr as *mut HipDevicePtr).cast(),
            (&mut src_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut acc_f_ptr as *mut HipDevicePtr).cast(),
            (&mut acc_i_ptr as *mut HipDevicePtr).cast(),
            (&mut cnt_ptr as *mut HipDevicePtr).cast(),
            (&mut oob_ptr as *mut HipDevicePtr).cast(),
            (&mut meta_ptr as *mut HipDevicePtr).cast(),
            (&mut dst_off as *mut u64).cast(),
            (&mut idx_off as *mut u64).cast(),
            (&mut src_off as *mut u64).cast(),
            (&mut slices_u64 as *mut u64).cast(),
            (&mut rank_u32 as *mut u32).cast(),
            (&mut dim_u32 as *mut u32).cast(),
            (&mut mode_u32 as *mut u32).cast(),
            (&mut inc_u32 as *mut u32).cast(),
            (&mut idx_i64 as *mut i32).cast(),
            (&mut dtype_code as *mut i32).cast(),
            (&mut unsigned_div as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_wave12_scatter_reduce_fwd` in
        // `HIP_WAVE12_SCATTER_REDUCE_FWD_SRC`; scratch buffers stay alive through sync.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_wave12_scatter_reduce_fwd",
                HIP_WAVE12_SCATTER_REDUCE_FWD_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_rocm(self) {
            mock_sim::sim_scatter_reduce_fwd(
                dst_buf.as_buf(),
                idx_buf.as_buf(),
                src_buf.as_buf(),
                &out,
                &dst,
                dst_off_sz,
                dim,
                &index,
                idx_off_sz,
                &src,
                src_off_sz,
                mode,
                include_self,
                unsigned_u64_div,
            )?;
        } else {
            check_device_err_flag(&oob_flag, OP)?;
        }
        Ok(out)
    }

    /// 11. Launches analytical `fire_hip_wave12_scatter_reduce_bwd` returning `(grad_dst, grad_src)`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_wave12_scatter_reduce_bwd(
        &self,
        grad_out: TensorView<'_>,
        out: TensorView<'_>,
        dst: TensorView<'_>,
        dim: usize,
        index: TensorView<'_>,
        src: TensorView<'_>,
        mode: u32,
        include_self: bool,
    ) -> FireResult<(RocmBuffer, RocmBuffer)> {
        const OP: &str = "RocmContext::run_wave12_scatter_reduce_bwd";
        validate_scatter_views(&dst, dim, &index, &src, mode, OP)?;
        let mut dtype_code = rocm_float_dtype_code(dst.dtype)?;
        if grad_out.dtype != dst.dtype || out.dtype != dst.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: dtype mismatch (dst={}, grad_out={}, out={})",
                dst.dtype, grad_out.dtype, out.dtype
            )));
        }
        if grad_out.shape != dst.shape || out.shape != dst.shape {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: grad_out ({}) and out ({}) must match dst shape ({})",
                grad_out.shape, out.shape, dst.shape
            )));
        }
        let mut idx_i64 = index_is_i64(index.dtype, OP, "index")?;
        let (g_buf, g_off_sz) = ensure_contiguous_rocm(self, &grad_out, OP, "grad_out")?;
        let (o_buf, o_off_sz) = ensure_contiguous_rocm(self, &out, OP, "out")?;
        let (dst_buf, dst_off_sz) = ensure_contiguous_rocm(self, &dst, OP, "dst")?;
        let (idx_buf, idx_off_sz) = ensure_contiguous_rocm(self, &index, OP, "index")?;
        let (src_buf, src_off_sz) = ensure_contiguous_rocm(self, &src, OP, "src")?;

        let dst_numel = dst.shape.checked_numel()?;
        let src_numel = src.shape.checked_numel()?;
        let idx_numel = index.shape.checked_numel()?;
        let dst_dim_len = if dst.shape.rank() == 0 {
            1
        } else {
            dst.shape.dims()[dim]
        };
        if dst_dim_len == 0 && idx_numel > 0 {
            return Err(FireError::OutOfBounds(format!(
                "{OP}: non-empty index cannot scatter into zero-sized dimension {dim}"
            )));
        }
        let gd_bytes = checked_bytes(dst_numel, dst.dtype.byte_size(), OP)?;
        let grad_dst = self.alloc_zeroed(gd_bytes)?;
        let grad_src = self.alloc_zeroed(checked_bytes(src_numel, src.dtype.byte_size(), OP)?)?;
        if dst_numel == 0 {
            return Ok((grad_dst, grad_src));
        }
        if idx_numel == 0 {
            if mode == 3 || mode == 4 {
                let gb = g_buf.as_buf().read_to_host_bytes()?;
                let ob = o_buf.as_buf().read_to_host_bytes()?;
                let mut out_gd = vec![0u8; gd_bytes];
                for p in 0..dst_numel {
                    let ov = read_float_at(&ob, out.dtype, o_off_sz + p)?;
                    let val = if ov.is_nan() {
                        f32::NAN
                    } else {
                        read_float_at(&gb, grad_out.dtype, g_off_sz + p)?
                    };
                    write_float_at(&mut out_gd, dst.dtype, p, val)?;
                }
                grad_dst.write_from_host_bytes(&out_gd)?;
            } else if g_off_sz == 0 && g_buf.as_buf().len() >= gd_bytes {
                self.pool
                    .copy_dtod(grad_dst.device_ptr(), g_buf.device_ptr(), gd_bytes)?;
            } else {
                let start = checked_bytes(g_off_sz, dst.dtype.byte_size(), OP)?;
                let end = start.checked_add(gd_bytes).ok_or_else(|| {
                    FireError::OutOfBounds(format!("{OP}: grad_out slice overflow"))
                })?;
                let gb = g_buf.as_buf().read_to_host_bytes()?;
                let slice = gb.get(start..end).ok_or_else(|| {
                    FireError::OutOfBounds(format!(
                        "{OP}: grad_out slice {start}..{end} out of bounds for {} bytes",
                        gb.len()
                    ))
                })?;
                grad_dst.write_from_host_bytes(slice)?;
            }
            return Ok((grad_dst, grad_src));
        }

        let (outer, _axis, inner) = validate_dim_and_layout(dst.shape, dim, OP)?;
        let slices_dst = outer
            .checked_mul(inner)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: slices_dst overflow")))?;
        if slices_dst == 0 {
            return Ok((grad_dst, grad_src));
        }

        let counts = self.alloc_zeroed(checked_bytes(dst_numel, 4, OP)?)?;
        let aux_cnt = self.alloc_zeroed(checked_bytes(dst_numel, 4, OP)?)?;
        let nz_prod = self.alloc_zeroed(checked_bytes(dst_numel, 4, OP)?)?;
        let oob_flag = self.alloc_zeroed(4)?;
        let meta_bytes = build_scatter_meta_bytes(dst.shape, index.shape, src.shape, OP)?;
        let meta_buf = self.alloc_from_bytes(&meta_bytes)?;

        let mut g_ptr = g_buf.device_ptr();
        let mut o_ptr = o_buf.device_ptr();
        let mut dst_ptr = dst_buf.device_ptr();
        let mut idx_ptr = idx_buf.device_ptr();
        let mut src_ptr = src_buf.device_ptr();
        let mut gd_ptr = grad_dst.device_ptr();
        let mut gs_ptr = grad_src.device_ptr();
        let mut cnt_ptr = counts.device_ptr();
        let mut aux_ptr = aux_cnt.device_ptr();
        let mut nzp_ptr = nz_prod.device_ptr();
        let mut oob_ptr = oob_flag.device_ptr();
        let mut meta_ptr = meta_buf.device_ptr();
        let mut g_off = checked_u64(g_off_sz, OP, "g_offset")?;
        let mut o_off = checked_u64(o_off_sz, OP, "out_offset")?;
        let mut dst_off = checked_u64(dst_off_sz, OP, "dst_offset")?;
        let mut idx_off = checked_u64(idx_off_sz, OP, "idx_offset")?;
        let mut src_off = checked_u64(src_off_sz, OP, "src_offset")?;
        let mut slices_u64 = checked_u64(slices_dst, OP, "slices_dst")?;
        let mut rank_u32 = checked_u32(dst.shape.rank(), OP, "rank")?;
        let mut dim_u32 = checked_u32(dim, OP, "dim")?;
        let mut mode_u32 = mode;
        let mut inc_u32 = u32::from(include_self);
        let grid_x = checked_grid_1d(slices_dst, OP)?;

        let mut args: [*mut c_void; 24] = [
            (&mut g_ptr as *mut HipDevicePtr).cast(),
            (&mut o_ptr as *mut HipDevicePtr).cast(),
            (&mut dst_ptr as *mut HipDevicePtr).cast(),
            (&mut idx_ptr as *mut HipDevicePtr).cast(),
            (&mut src_ptr as *mut HipDevicePtr).cast(),
            (&mut gd_ptr as *mut HipDevicePtr).cast(),
            (&mut gs_ptr as *mut HipDevicePtr).cast(),
            (&mut cnt_ptr as *mut HipDevicePtr).cast(),
            (&mut aux_ptr as *mut HipDevicePtr).cast(),
            (&mut nzp_ptr as *mut HipDevicePtr).cast(),
            (&mut oob_ptr as *mut HipDevicePtr).cast(),
            (&mut meta_ptr as *mut HipDevicePtr).cast(),
            (&mut g_off as *mut u64).cast(),
            (&mut o_off as *mut u64).cast(),
            (&mut dst_off as *mut u64).cast(),
            (&mut idx_off as *mut u64).cast(),
            (&mut src_off as *mut u64).cast(),
            (&mut slices_u64 as *mut u64).cast(),
            (&mut rank_u32 as *mut u32).cast(),
            (&mut dim_u32 as *mut u32).cast(),
            (&mut mode_u32 as *mut u32).cast(),
            (&mut inc_u32 as *mut u32).cast(),
            (&mut idx_i64 as *mut i32).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_wave12_scatter_reduce_bwd` in
        // `HIP_WAVE12_SCATTER_REDUCE_BWD_SRC`; scratch buffers stay alive through sync.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_wave12_scatter_reduce_bwd",
                HIP_WAVE12_SCATTER_REDUCE_BWD_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_rocm(self) {
            mock_sim::sim_scatter_reduce_bwd(
                g_buf.as_buf(),
                o_buf.as_buf(),
                dst_buf.as_buf(),
                idx_buf.as_buf(),
                src_buf.as_buf(),
                &grad_dst,
                &grad_src,
                &grad_out,
                g_off_sz,
                &out,
                o_off_sz,
                &dst,
                dst_off_sz,
                dim,
                &index,
                idx_off_sz,
                &src,
                src_off_sz,
                mode,
                include_self,
            )?;
        } else {
            check_device_err_flag(&oob_flag, OP)?;
        }
        Ok((grad_dst, grad_src))
    }

    /// 12. Launches ragged `fire_hip_wave12_segment_reduce_fwd` along axis 0
    ///     (`mode`: `0=sum`, `1=mean`, `2=max`, `3=min`, `4=prod`).
    pub fn run_wave12_segment_reduce_fwd(
        &self,
        data: TensorView<'_>,
        lengths: TensorView<'_>,
        mode: u32,
        initial: Option<f64>,
    ) -> FireResult<RocmBuffer> {
        self.run_wave12_segment_reduce_fwd_impl(data, lengths, mode, initial, None)
    }

    fn run_wave12_segment_reduce_fwd_impl(
        &self,
        data: TensorView<'_>,
        lengths: TensorView<'_>,
        mode: u32,
        initial: Option<f64>,
        init_i64_override: Option<i64>,
    ) -> FireResult<RocmBuffer> {
        const OP: &str = "RocmContext::run_wave12_segment_reduce_fwd";
        if mode > 4 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: invalid segment_reduce mode {mode} (expected 0=sum, 1=mean, 2=max, 3=min, 4=prod)"
            )));
        }
        if data.shape.rank() == 0 {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: data must have rank >= 1, got {}",
                data.shape
            )));
        }
        if lengths.shape.rank() != 1 {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: lengths must be 1-D, got {}",
                lengths.shape
            )));
        }
        if mode != 1 && is_wave13_ext_int(data.dtype) {
            let (_outer, _axis_len, inner) = validate_dim_and_layout(data.shape, 0, OP)?;
            let out_numel = lengths.shape.dims()[0].checked_mul(inner).ok_or_else(|| {
                FireError::InvalidArgument(format!("{OP}: output numel overflow"))
            })?;
            let data_numel = data.shape.checked_numel()?;
            let data_strides = Strides::contiguous(data.shape);
            let (data_i64, adj_init, adj_init_i64, flip_msb) = if data.dtype == DType::U64 {
                let dc = self.run_contiguous_copy(data)?;
                if mode == 2 || mode == 3 {
                    let mapped_i64 =
                        initial.map(|v| ((v as u64) ^ 0x8000_0000_0000_0000u64) as i64);
                    (xor_u64_msb(self, &dc, data_numel)?, None, mapped_i64, true)
                } else {
                    let mapped_i64 = initial.map(|v| (v as u64) as i64);
                    (dc, None, mapped_i64, false)
                }
            } else {
                let default_i64 = if initial.is_none() && (mode == 2 || mode == 3) {
                    match (data.dtype, mode) {
                        (DType::I16, 2) => Some(i64::from(i16::MIN)),
                        (DType::I16, 3) => Some(i64::from(i16::MAX)),
                        (DType::U16, 2) => Some(0i64),
                        (DType::U16, 3) => Some(i64::from(u16::MAX)),
                        (DType::U32, 2) => Some(0i64),
                        (DType::U32, 3) => Some(i64::from(u32::MAX)),
                        _ => None,
                    }
                } else {
                    None
                };
                (
                    self.run_cast_dtype(data, DType::I64)?,
                    initial,
                    default_i64,
                    false,
                )
            };
            let data_st = StorageBuffer::Rocm(data_i64);
            let out_i64 = self.run_wave12_segment_reduce_fwd_impl(
                TensorView {
                    buf: &data_st,
                    shape: data.shape,
                    strides: &data_strides,
                    offset: 0,
                    dtype: DType::I64,
                },
                lengths,
                mode,
                adj_init,
                adj_init_i64,
            )?;
            return if data.dtype == DType::U64 {
                if flip_msb {
                    xor_u64_msb(self, &out_i64, out_numel)
                } else {
                    Ok(out_i64)
                }
            } else {
                narrow_i64_buf(self, out_i64, out_numel, data.dtype)
            };
        }
        let mut dtype_code = if mode == 1 {
            rocm_float_dtype_code(data.dtype)?
        } else {
            wave12_scalar_dtype_code(data.dtype)?
        };
        let mut len_i64 = index_is_i64(lengths.dtype, OP, "lengths")?;
        let (d_buf, d_off_sz) = ensure_contiguous_rocm(self, &data, OP, "data")?;
        let (l_buf, l_off_sz) = ensure_contiguous_rocm(self, &lengths, OP, "lengths")?;

        let (_outer, axis_len, inner) = validate_dim_and_layout(data.shape, 0, OP)?;
        let num_segs = lengths.shape.dims()[0];
        let total = num_segs
            .checked_mul(inner)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: output numel overflow")))?;
        let out = self.alloc_zeroed(checked_bytes(total, data.dtype.byte_size(), OP)?)?;
        if total == 0 {
            validate_segment_lengths_rocm(
                l_buf.as_buf(),
                l_off_sz,
                num_segs,
                axis_len,
                lengths.dtype,
                OP,
            )?;
            return Ok(out);
        }

        let err_flag = self.alloc_zeroed(4)?;
        let mut d_ptr = d_buf.device_ptr();
        let mut l_ptr = l_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut err_ptr = err_flag.device_ptr();
        let mut d_off = checked_u64(d_off_sz, OP, "d_offset")?;
        let mut l_off = checked_u64(l_off_sz, OP, "l_offset")?;
        let mut axis_u64 = checked_u64(axis_len, OP, "axis_len")?;
        let mut segs_u64 = checked_u64(num_segs, OP, "num_segs")?;
        let mut inner_u64 = checked_u64(inner, OP, "inner")?;
        let mut mode_u32 = mode;
        let mut has_init = u32::from(initial.is_some() || init_i64_override.is_some());
        let mut init_f32 = initial.unwrap_or(0.0) as f32;
        let mut init_i64 = init_i64_override.unwrap_or_else(|| initial.unwrap_or(0.0) as i64);
        let grid_x = checked_grid_1d(total, OP)?;

        let mut args: [*mut c_void; 15] = [
            (&mut d_ptr as *mut HipDevicePtr).cast(),
            (&mut l_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut err_ptr as *mut HipDevicePtr).cast(),
            (&mut d_off as *mut u64).cast(),
            (&mut l_off as *mut u64).cast(),
            (&mut axis_u64 as *mut u64).cast(),
            (&mut segs_u64 as *mut u64).cast(),
            (&mut inner_u64 as *mut u64).cast(),
            (&mut mode_u32 as *mut u32).cast(),
            (&mut has_init as *mut u32).cast(),
            (&mut init_f32 as *mut f32).cast(),
            (&mut init_i64 as *mut i64).cast(),
            (&mut len_i64 as *mut i32).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_wave12_segment_reduce_fwd` in
        // `HIP_WAVE12_SEGMENT_REDUCE_FWD_SRC`; buffers were bounds-checked above.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_wave12_segment_reduce_fwd",
                HIP_WAVE12_SEGMENT_REDUCE_FWD_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_rocm(self) {
            mock_sim::sim_segment_reduce_fwd(
                d_buf.as_buf(),
                l_buf.as_buf(),
                &out,
                d_off_sz,
                l_off_sz,
                axis_len,
                num_segs,
                inner,
                mode,
                initial,
                init_i64_override,
                lengths.dtype,
                data.dtype,
            )?;
        } else {
            check_segment_err_flag(&err_flag, OP)?;
        }
        Ok(out)
    }

    /// 13. Launches analytical `fire_hip_wave12_segment_reduce_bwd` along axis 0
    ///     (`mode`: `0=sum`, `1=mean`, `2=max`, `3=min`, `4=prod`).
    pub fn run_wave12_segment_reduce_bwd(
        &self,
        grad_out: TensorView<'_>,
        out: TensorView<'_>,
        data: TensorView<'_>,
        lengths: TensorView<'_>,
        mode: u32,
    ) -> FireResult<RocmBuffer> {
        const OP: &str = "RocmContext::run_wave12_segment_reduce_bwd";
        if mode > 4 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: invalid segment_reduce mode {mode} (expected 0=sum, 1=mean, 2=max, 3=min, 4=prod)"
            )));
        }
        if data.shape.rank() == 0 {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: data must have rank >= 1, got {}",
                data.shape
            )));
        }
        if lengths.shape.rank() != 1 {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: lengths must be 1-D, got {}",
                lengths.shape
            )));
        }
        let mut dtype_code = rocm_float_dtype_code(data.dtype)?;
        if grad_out.dtype != data.dtype || out.dtype != data.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: dtype mismatch (data={}, grad_out={}, out={})",
                data.dtype, grad_out.dtype, out.dtype
            )));
        }
        let mut len_i64 = index_is_i64(lengths.dtype, OP, "lengths")?;
        let (g_buf, g_off_sz) = ensure_contiguous_rocm(self, &grad_out, OP, "grad_out")?;
        let (o_buf, o_off_sz) = ensure_contiguous_rocm(self, &out, OP, "out")?;
        let (d_buf, d_off_sz) = ensure_contiguous_rocm(self, &data, OP, "data")?;
        let (l_buf, l_off_sz) = ensure_contiguous_rocm(self, &lengths, OP, "lengths")?;

        let (_outer, axis_len, inner) = validate_dim_and_layout(data.shape, 0, OP)?;
        let num_segs = lengths.shape.dims()[0];
        let seg_total = num_segs
            .checked_mul(inner)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: segment numel overflow")))?;
        if grad_out.shape.checked_numel()? != seg_total || out.shape.checked_numel()? != seg_total {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: grad_out ({}) and out ({}) must have {seg_total} elements",
                grad_out.shape, out.shape
            )));
        }

        let data_numel = data.shape.checked_numel()?;
        let grad_data =
            self.alloc_zeroed(checked_bytes(data_numel, data.dtype.byte_size(), OP)?)?;
        if seg_total == 0 || data_numel == 0 {
            validate_segment_lengths_rocm(
                l_buf.as_buf(),
                l_off_sz,
                num_segs,
                axis_len,
                lengths.dtype,
                OP,
            )?;
            return Ok(grad_data);
        }

        let err_flag = self.alloc_zeroed(4)?;
        let mut g_ptr = g_buf.device_ptr();
        let mut o_ptr = o_buf.device_ptr();
        let mut d_ptr = d_buf.device_ptr();
        let mut l_ptr = l_buf.device_ptr();
        let mut gd_ptr = grad_data.device_ptr();
        let mut err_ptr = err_flag.device_ptr();
        let mut g_off = checked_u64(g_off_sz, OP, "g_offset")?;
        let mut o_off = checked_u64(o_off_sz, OP, "o_offset")?;
        let mut d_off = checked_u64(d_off_sz, OP, "d_offset")?;
        let mut l_off = checked_u64(l_off_sz, OP, "l_offset")?;
        let mut axis_u64 = checked_u64(axis_len, OP, "axis_len")?;
        let mut segs_u64 = checked_u64(num_segs, OP, "num_segs")?;
        let mut inner_u64 = checked_u64(inner, OP, "inner")?;
        let mut mode_u32 = mode;
        let grid_x = checked_grid_1d(seg_total, OP)?;

        let mut args: [*mut c_void; 16] = [
            (&mut g_ptr as *mut HipDevicePtr).cast(),
            (&mut o_ptr as *mut HipDevicePtr).cast(),
            (&mut d_ptr as *mut HipDevicePtr).cast(),
            (&mut l_ptr as *mut HipDevicePtr).cast(),
            (&mut gd_ptr as *mut HipDevicePtr).cast(),
            (&mut err_ptr as *mut HipDevicePtr).cast(),
            (&mut g_off as *mut u64).cast(),
            (&mut o_off as *mut u64).cast(),
            (&mut d_off as *mut u64).cast(),
            (&mut l_off as *mut u64).cast(),
            (&mut axis_u64 as *mut u64).cast(),
            (&mut segs_u64 as *mut u64).cast(),
            (&mut inner_u64 as *mut u64).cast(),
            (&mut mode_u32 as *mut u32).cast(),
            (&mut len_i64 as *mut i32).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_wave12_segment_reduce_bwd` in
        // `HIP_WAVE12_SEGMENT_REDUCE_BWD_SRC`; buffers were bounds-checked above.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_wave12_segment_reduce_bwd",
                HIP_WAVE12_SEGMENT_REDUCE_BWD_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_rocm(self) {
            mock_sim::sim_segment_reduce_bwd(
                g_buf.as_buf(),
                o_buf.as_buf(),
                d_buf.as_buf(),
                l_buf.as_buf(),
                &grad_data,
                g_off_sz,
                o_off_sz,
                d_off_sz,
                l_off_sz,
                axis_len,
                num_segs,
                inner,
                mode,
                lengths.dtype,
                data.dtype,
            )?;
        } else {
            check_segment_err_flag(&err_flag, OP)?;
        }
        Ok(grad_data)
    }

    /// 14. Launches `fire_hip_wave12_order_stats` (`0=median`, `1=quantile`, `2=kthvalue`,
    ///     `3=mode`, `4=nanmedian`, `5=nanquantile`), returning `(values, i64_indices)`.
    pub fn run_wave12_order_stats(
        &self,
        x: TensorView<'_>,
        dim: usize,
        mode: u32,
        param: f64,
    ) -> FireResult<(RocmBuffer, RocmBuffer)> {
        const OP: &str = "RocmContext::run_wave12_order_stats";
        if mode > 5 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: invalid order_stats mode {mode} (expected 0=median, 1=quantile, 2=kthvalue, 3=mode, 4=nanmedian, 5=nanquantile)"
            )));
        }
        if !matches!(mode, 1 | 5) && is_wave13_ext_int(x.dtype) {
            let (outer, _axis_len, inner) = validate_dim_and_layout(x.shape, dim, OP)?;
            let slices = outer.checked_mul(inner).ok_or_else(|| {
                FireError::InvalidArgument(format!("{OP}: slices overflow usize"))
            })?;
            let x_numel = x.shape.checked_numel()?;
            let x_strides = Strides::contiguous(x.shape);
            let x_i64 = if x.dtype == DType::U64 {
                let xc = self.run_contiguous_copy(x)?;
                xor_u64_msb(self, &xc, x_numel)?
            } else {
                self.run_cast_dtype(x, DType::I64)?
            };
            let x_st = StorageBuffer::Rocm(x_i64);
            let (vals_i64, idxs) = self.run_wave12_order_stats(
                TensorView {
                    buf: &x_st,
                    shape: x.shape,
                    strides: &x_strides,
                    offset: 0,
                    dtype: DType::I64,
                },
                dim,
                mode,
                param,
            )?;
            let vals = if x.dtype == DType::U64 {
                xor_u64_msb(self, &vals_i64, slices)?
            } else {
                narrow_i64_buf(self, vals_i64, slices, x.dtype)?
            };
            return Ok((vals, idxs));
        }
        let mut dtype_code = if mode == 1 || mode == 5 {
            rocm_float_dtype_code(x.dtype)?
        } else {
            wave12_scalar_dtype_code(x.dtype)?
        };
        let (x_buf, x_off_sz) = ensure_contiguous_rocm(self, &x, OP, "x")?;
        let (outer, axis_len, inner) = validate_dim_and_layout(x.shape, dim, OP)?;
        if axis_len == 0 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: cannot compute order statistic over empty dimension {dim}"
            )));
        }
        if mode == 2 {
            if !param.is_finite()
                || param < 1.0
                || param > (axis_len as f64)
                || (param as usize) > axis_len
            {
                return Err(FireError::InvalidArgument(format!(
                    "{OP}: kthvalue k={param} out of range 1..={axis_len}"
                )));
            }
        } else if (mode == 1 || mode == 5) && (!param.is_finite() || !(0.0..=1.0).contains(&param))
        {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: quantile q={param} must be in [0.0, 1.0]"
            )));
        }
        let slices = outer
            .checked_mul(inner)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: slices overflow usize")))?;
        let out_vals = self.alloc_zeroed(checked_bytes(slices, x.dtype.byte_size(), OP)?)?;
        let out_idxs = self.alloc_zeroed(checked_bytes(slices, 8, OP)?)?;
        if slices == 0 {
            return Ok((out_vals, out_idxs));
        }

        let total = slices
            .checked_mul(axis_len)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: scratch numel overflow")))?;
        let is_flt = x.dtype.is_floating_point();
        let scratch_f32 = if is_flt {
            self.alloc_zeroed(checked_bytes(total, 4, OP)?)?
        } else {
            self.alloc_zeroed(0)?
        };
        let scratch_i64 = if !is_flt {
            self.alloc_zeroed(checked_bytes(total, 8, OP)?)?
        } else {
            self.alloc_zeroed(0)?
        };
        let scratch_idx = self.alloc_zeroed(checked_bytes(total, 4, OP)?)?;

        let mut x_ptr = x_buf.device_ptr();
        let mut sf_ptr = scratch_f32.device_ptr();
        let mut si_ptr = scratch_i64.device_ptr();
        let mut sidx_ptr = scratch_idx.device_ptr();
        let mut ov_ptr = out_vals.device_ptr();
        let mut oi_ptr = out_idxs.device_ptr();
        let mut x_off = checked_u64(x_off_sz, OP, "x_offset")?;
        let mut outer_u64 = checked_u64(outer, OP, "outer")?;
        let mut axis_u32 = checked_u32(axis_len, OP, "axis_len")?;
        let mut inner_u64 = checked_u64(inner, OP, "inner")?;
        let mut mode_u32 = mode;
        let mut param_f32 = param as f32;
        let grid_x = checked_grid_1d(slices, OP)?;

        let mut args: [*mut c_void; 13] = [
            (&mut x_ptr as *mut HipDevicePtr).cast(),
            (&mut sf_ptr as *mut HipDevicePtr).cast(),
            (&mut si_ptr as *mut HipDevicePtr).cast(),
            (&mut sidx_ptr as *mut HipDevicePtr).cast(),
            (&mut ov_ptr as *mut HipDevicePtr).cast(),
            (&mut oi_ptr as *mut HipDevicePtr).cast(),
            (&mut x_off as *mut u64).cast(),
            (&mut outer_u64 as *mut u64).cast(),
            (&mut axis_u32 as *mut u32).cast(),
            (&mut inner_u64 as *mut u64).cast(),
            (&mut mode_u32 as *mut u32).cast(),
            (&mut param_f32 as *mut f32).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_wave12_order_stats` in `HIP_WAVE12_ORDER_STATS_SRC`;
        // scratch buffers stay alive through synchronous stream completion.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_wave12_order_stats",
                HIP_WAVE12_ORDER_STATS_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_rocm(self) {
            mock_sim::sim_order_stats(
                x_buf.as_buf(),
                &out_vals,
                &out_idxs,
                x_off_sz,
                outer,
                axis_len,
                inner,
                mode,
                param_f32,
                x.dtype,
            )?;
        }
        Ok((out_vals, out_idxs))
    }
}
