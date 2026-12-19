//! Reductions (`logsumexp`, `amax`/`amin`, `nan_reduce`, `prod`), fused `addcmul`/`addcdiv`,
//! elementwise predicates, `scatter_reduce`, `segment_reduce`, and order-statistics CUDA dispatch.

use fire_types::{DType, FireError, FireResult, Shape, Strides};

use super::{
    arg_ptr, checked_elem_bytes, checked_range_bytes, checked_u32, checked_u64,
    cuda_buf_to_cpu_storage, cuda_view_to_cpu, ensure_buf_capacity, grid_1d_unclamped as grid_1d,
    is_mock_cuda, u64_slice_to_le_bytes, validate_strided_cuda_bounds, CudaBufRef, BLOCK_1D,
};
use crate::cpu::dropin_ops::{
    run_dropin_pred, run_kthvalue_dim, run_median_dim, run_mode_dim, run_nan_reduce_dim,
    run_quantile_dim, run_scatter_reduce, run_scatter_reduce_backward, run_segment_reduce,
    run_segment_reduce_backward,
};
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
    CUDA_WAVE12_ORDER_STATS_SRC, CUDA_WAVE12_PROD_BWD_SRC, CUDA_WAVE12_PROD_FWD_SRC,
    CUDA_WAVE12_SCATTER_REDUCE_BWD_SRC, CUDA_WAVE12_SCATTER_REDUCE_FWD_SRC,
    CUDA_WAVE12_SEGMENT_REDUCE_BWD_SRC, CUDA_WAVE12_SEGMENT_REDUCE_FWD_SRC,
    CUDA_WAVE12_UNARY_PRED_SRC,
};
use crate::cuda::pool::CudaBuffer;
use crate::cuda::CudaContext;
use crate::dispatch_dropin::{DropinPredOp, QuantileInterp, ScatterReduceMode, SegmentReduceMode};
use crate::{cpu_pool, rebind_view, StorageBuffer, TensorView};

#[inline]
pub(super) fn index_is_i64(dtype: DType, op: &str, label: &str) -> FireResult<i32> {
    match dtype {
        DType::I32 => Ok(0),
        DType::I64 => Ok(1),
        other => Err(FireError::DTypeMismatch(format!(
            "{op}: '{label}' must have dtype I32 or I64, got {other}"
        ))),
    }
}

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
pub(super) fn axis_layout(
    shape: &Shape,
    dim: usize,
    op: &str,
) -> FireResult<(usize, usize, usize)> {
    let dims = shape.dims();
    if dims.is_empty() {
        if dim != 0 {
            return Err(FireError::InvalidArgument(format!(
                "{op}: dimension {dim} out of range for 0-D scalar"
            )));
        }
        return Ok((1, 1, 1));
    }
    if dim >= dims.len() {
        return Err(FireError::InvalidArgument(format!(
            "{op}: dimension {dim} out of range for shape {shape}"
        )));
    }
    let outer = dims[..dim]
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| FireError::InvalidArgument(format!("{op}: outer dimension overflow")))?;
    let axis_len = dims[dim];
    let inner = dims[dim + 1..]
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| FireError::InvalidArgument(format!("{op}: inner dimension overflow")))?;
    Ok((outer, axis_len, inner))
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

#[inline]
fn decode_scatter_reduce_mode(mode: u32, op: &str) -> FireResult<ScatterReduceMode> {
    match mode {
        0 => Ok(ScatterReduceMode::Sum),
        1 => Ok(ScatterReduceMode::Prod),
        2 => Ok(ScatterReduceMode::Mean),
        3 => Ok(ScatterReduceMode::Amax),
        4 => Ok(ScatterReduceMode::Amin),
        other => Err(FireError::InvalidArgument(format!(
            "{op}: invalid mode {other} (expected 0=sum, 1=prod, 2=mean, 3=amax, 4=amin)"
        ))),
    }
}

#[inline]
fn decode_segment_reduce_mode(mode: u32, op: &str) -> FireResult<SegmentReduceMode> {
    match mode {
        0 => Ok(SegmentReduceMode::Sum),
        1 => Ok(SegmentReduceMode::Mean),
        2 => Ok(SegmentReduceMode::Max),
        3 => Ok(SegmentReduceMode::Min),
        4 => Ok(SegmentReduceMode::Prod),
        other => Err(FireError::InvalidArgument(format!(
            "{op}: invalid mode {other} (expected 0=sum, 1=mean, 2=max, 3=min, 4=prod)"
        ))),
    }
}

pub(super) fn read_host_i64_indices(
    buf: &CudaBuffer,
    offset: usize,
    count: usize,
    dtype: DType,
    op: &str,
    label: &str,
) -> FireResult<Vec<i64>> {
    if count == 0 {
        return Ok(Vec::new());
    }
    let bytes = buf.read_to_host_bytes()?;
    let elem_bytes = dtype.byte_size();
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let elem_idx = offset.checked_add(i).ok_or_else(|| {
            FireError::OutOfBounds(format!("{op}: {label} index overflow at {i}"))
        })?;
        let start = elem_idx.checked_mul(elem_bytes).ok_or_else(|| {
            FireError::OutOfBounds(format!("{op}: {label} byte offset overflow at {i}"))
        })?;
        let end = start.checked_add(elem_bytes).ok_or_else(|| {
            FireError::OutOfBounds(format!("{op}: {label} byte end overflow at {i}"))
        })?;
        let sl = bytes.get(start..end).ok_or_else(|| {
            FireError::OutOfBounds(format!(
                "{op}: {label} element {i} ({start}..{end}) out of bounds for {} bytes",
                bytes.len()
            ))
        })?;
        let raw = match dtype {
            DType::I32 => i64::from(i32::from_le_bytes([sl[0], sl[1], sl[2], sl[3]])),
            DType::I64 => {
                i64::from_le_bytes([sl[0], sl[1], sl[2], sl[3], sl[4], sl[5], sl[6], sl[7]])
            }
            other => {
                return Err(FireError::DTypeMismatch(format!(
                    "{op}: {label} must have dtype I32 or I64, got {other}"
                )));
            }
        };
        out.push(raw);
    }
    Ok(out)
}

fn read_host_lengths(
    buf: &CudaBuffer,
    offset: usize,
    count: usize,
    dtype: DType,
    op: &str,
) -> FireResult<Vec<usize>> {
    let raw_lens = read_host_i64_indices(buf, offset, count, dtype, op, "lengths")?;
    let mut out = Vec::with_capacity(raw_lens.len());
    for (i, raw) in raw_lens.into_iter().enumerate() {
        let len = usize::try_from(raw).map_err(|_| {
            FireError::InvalidArgument(format!(
                "{op}: segment length {raw} at index {i} must be non-negative"
            ))
        })?;
        out.push(len);
    }
    Ok(out)
}

fn validate_host_lengths(
    buf: &CudaBuffer,
    offset: usize,
    count: usize,
    dtype: DType,
    axis_len: usize,
    op: &str,
) -> FireResult<Vec<usize>> {
    let lens = read_host_lengths(buf, offset, count, dtype, op)?;
    let total_len = lens
        .iter()
        .try_fold(0usize, |acc, &l| acc.checked_add(l))
        .ok_or_else(|| {
            FireError::InvalidArgument(format!("{op}: sum of lengths overflows usize"))
        })?;
    if total_len != axis_len {
        return Err(FireError::InvalidArgument(format!(
            "{op}: sum of lengths ({total_len}) must equal data.shape[0] ({axis_len})"
        )));
    }
    Ok(lens)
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
    #[inline]
    pub(super) fn require_cuda_buf<'a>(
        &self,
        view: &TensorView<'a>,
        op: &str,
        label: &str,
    ) -> FireResult<&'a CudaBuffer> {
        let StorageBuffer::Cuda(buf) = view.buf else {
            return Err(FireError::DeviceMismatch(format!(
                "{op}: expected Device::Cuda storage for '{label}', got {}",
                view.buf.device()
            )));
        };
        if !buf.belongs_to_pool(&self.pool) {
            return Err(FireError::DeviceMismatch(format!(
                "{op}: buffer '{label}' (cuda:{}) does not belong to cuda:{}'s pool/context",
                buf.ordinal(),
                self.ordinal
            )));
        }
        Ok(buf)
    }

    pub(super) fn ensure_contiguous_cuda<'a>(
        &self,
        view: TensorView<'a>,
        op: &str,
        label: &str,
    ) -> FireResult<(CudaBufRef<'a>, usize)> {
        let buf = self.require_cuda_buf(&view, op, label)?;
        let numel = view.shape.checked_numel()?;
        let elem_bytes = view.dtype.byte_size();
        if view.is_contiguous() {
            if numel > 0 {
                let req = checked_range_bytes(view.offset, numel, elem_bytes, op, label)?;
                ensure_buf_capacity(buf, req, op, label)?;
            }
            return Ok((CudaBufRef::Borrowed(buf), view.offset));
        }
        if numel == 0 {
            return Ok((CudaBufRef::Owned(self.pool.alloc_zeroed(0)?), 0));
        }
        let owned = self.run_contiguous_copy(view)?;
        Ok((CudaBufRef::Owned(owned), 0))
    }

    pub(super) fn check_oob_flag(
        &self,
        oob_flag: &CudaBuffer,
        op: &str,
        dim_size: usize,
    ) -> FireResult<()> {
        let raw = oob_flag.read_to_host_bytes()?;
        if raw.len() >= 4 && u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) != 0 {
            return Err(FireError::OutOfBounds(format!(
                "{op}: index out of bounds for dimension size {dim_size}"
            )));
        }
        Ok(())
    }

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

    /// 10. `scatter_reduce` forward (`mode`: `0=sum, 1=prod, 2=mean, 3=amax, 4=amin`).
    #[allow(clippy::too_many_arguments)]
    pub fn run_wave12_scatter_reduce_fwd(
        &self,
        dst: TensorView<'_>,
        dim: usize,
        index: TensorView<'_>,
        src: TensorView<'_>,
        mode: u32,
        include_self: bool,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "run_wave12_scatter_reduce_fwd";
        if mode > 4 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: invalid mode {mode} (expected 0=sum, 1=prod, 2=mean, 3=amax, 4=amin)"
            )));
        }
        if dst.dtype != src.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: dst dtype {} does not match src dtype {}",
                dst.dtype, src.dtype
            )));
        }
        let mut dtype_code = cuda_float_dtype_code(dst.dtype)?;
        let mut idx_is_i64 = index_is_i64(index.dtype, OP, "index")?;

        let rank = dst.shape.rank();
        if index.shape.rank() != rank || src.shape.rank() != rank {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: rank mismatch dst={}, index={}, src={}",
                dst.shape, index.shape, src.shape
            )));
        }
        if rank == 0 {
            if dim != 0 {
                return Err(FireError::InvalidArgument(format!(
                    "{OP}: dim {dim} out of range for 0-D scalar"
                )));
            }
        } else if dim >= rank {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: dim {dim} out of range for shape {}",
                dst.shape
            )));
        }
        let dst_dims = dst.shape.dims();
        let idx_dims = index.shape.dims();
        let src_dims = src.shape.dims();
        for d in 0..rank {
            if idx_dims[d] > src_dims[d] {
                return Err(FireError::ShapeMismatch(format!(
                    "{OP}: index dim {d} ({}) exceeds src dim ({})",
                    idx_dims[d], src_dims[d]
                )));
            }
            if d != dim && idx_dims[d] > dst_dims[d] {
                return Err(FireError::ShapeMismatch(format!(
                    "{OP}: index dim {d} ({}) exceeds dst dim ({})",
                    idx_dims[d], dst_dims[d]
                )));
            }
        }

        let (dst_buf, dst_off_sz) = self.ensure_contiguous_cuda(dst, OP, "dst")?;
        let (idx_buf, idx_off_sz) = self.ensure_contiguous_cuda(index, OP, "index")?;
        let (src_buf, src_off_sz) = self.ensure_contiguous_cuda(src, OP, "src")?;

        let dst_numel = dst.shape.checked_numel()?;
        let idx_numel = index.shape.checked_numel()?;
        let dst_dim_len = if rank == 0 { 1 } else { dst_dims[dim] };
        if dst_dim_len == 0 && idx_numel > 0 {
            return Err(FireError::OutOfBounds(format!(
                "{OP}: non-empty index cannot scatter into zero-sized dimension {dim}"
            )));
        }
        let out_bytes = checked_elem_bytes(dst_numel, dst.dtype.byte_size(), OP, "out")?;
        let mut out = self.pool.alloc_uninit(out_bytes)?;
        if dst_numel == 0 {
            return Ok(out);
        }

        let dst_slices = dst_dims
            .iter()
            .enumerate()
            .filter(|&(d, _)| d != dim)
            .try_fold(1usize, |acc, (_, &sz)| acc.checked_mul(sz))
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: dst_slices overflow")))?;

        let meta_buf = if rank > 0 {
            let dst_st = Strides::contiguous(dst.shape);
            let idx_st = Strides::contiguous(index.shape);
            let src_st = Strides::contiguous(src.shape);
            let mut meta = Vec::with_capacity(rank.saturating_mul(5));
            for &d in dst_dims {
                meta.push(checked_u64(d, OP, "dst_dim")?);
            }
            for &s in dst_st.as_slice() {
                meta.push(checked_u64(s, OP, "dst_stride")?);
            }
            for &d in idx_dims {
                meta.push(checked_u64(d, OP, "idx_dim")?);
            }
            for &s in idx_st.as_slice() {
                meta.push(checked_u64(s, OP, "idx_stride")?);
            }
            for &s in src_st.as_slice() {
                meta.push(checked_u64(s, OP, "src_stride")?);
            }
            Some(self.pool.alloc_from_bytes(&u64_slice_to_le_bytes(&meta))?)
        } else {
            None
        };

        let acc_f32 = self
            .pool
            .alloc_uninit(checked_elem_bytes(dst_numel, 4, OP, "acc_f32")?)?;
        let counts = self
            .pool
            .alloc_uninit(checked_elem_bytes(dst_numel, 4, OP, "counts")?)?;
        let oob_flag = self.pool.alloc_zeroed(4)?;

        let grid = grid_1d(dst_slices, OP)?;
        let mut dst_ptr = dst_buf.device_ptr();
        let mut idx_ptr = idx_buf.device_ptr();
        let mut src_ptr = src_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut acc_ptr = acc_f32.device_ptr();
        let mut cnt_ptr = counts.device_ptr();
        let mut oob_ptr = oob_flag.device_ptr();
        let mut meta_ptr = meta_buf.as_ref().map_or(0u64, CudaBuffer::device_ptr);
        let mut dst_off = checked_u64(dst_off_sz, OP, "dst_off")?;
        let mut idx_off = checked_u64(idx_off_sz, OP, "idx_off")?;
        let mut src_off = checked_u64(src_off_sz, OP, "src_off")?;
        let mut slices_u64 = checked_u64(dst_slices, OP, "dst_slices")?;
        let mut rank_u32 = checked_u32(rank, OP, "rank")?;
        let mut dim_u32 = checked_u32(dim, OP, "dim")?;
        let mut mode_u32 = mode;
        let mut inc_i32 = i32::from(include_self);
        let mut args = [
            arg_ptr(&mut dst_ptr),
            arg_ptr(&mut idx_ptr),
            arg_ptr(&mut src_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut acc_ptr),
            arg_ptr(&mut cnt_ptr),
            arg_ptr(&mut oob_ptr),
            arg_ptr(&mut meta_ptr),
            arg_ptr(&mut dst_off),
            arg_ptr(&mut idx_off),
            arg_ptr(&mut src_off),
            arg_ptr(&mut slices_u64),
            arg_ptr(&mut rank_u32),
            arg_ptr(&mut dim_u32),
            arg_ptr(&mut mode_u32),
            arg_ptr(&mut inc_i32),
            arg_ptr(&mut idx_is_i64),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: All buffers belong to `self.pool` with checked capacities; `meta_ptr` is only
        // read when `rank > 0`; `args` matches `fire_cuda_wave12_scatter_reduce_fwd` ABI exactly.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_wave12_scatter_reduce_fwd",
                CUDA_WAVE12_SCATTER_REDUCE_FWD_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        self.check_oob_flag(&oob_flag, OP, dst_dim_len)?;
        if is_mock_cuda(self) {
            let sr_mode = decode_scatter_reduce_mode(mode, OP)?;
            let h_dst = cuda_view_to_cpu(dst)?;
            let h_idx = cuda_view_to_cpu(index)?;
            let h_src = cuda_view_to_cpu(src)?;
            let cpu_out = run_scatter_reduce(
                cpu_pool(),
                rebind_view(dst, &h_dst),
                dim,
                rebind_view(index, &h_idx),
                rebind_view(src, &h_src),
                sr_mode,
                include_self,
            )?;
            out.write_from_host_bytes(cpu_out.as_slice())?;
        }
        Ok(out)
    }

    /// 11. `scatter_reduce` analytical backward returning `(grad_dst, grad_src)`.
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
    ) -> FireResult<(CudaBuffer, CudaBuffer)> {
        const OP: &str = "run_wave12_scatter_reduce_bwd";
        if mode > 4 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: invalid mode {mode} (expected 0=sum, 1=prod, 2=mean, 3=amax, 4=amin)"
            )));
        }
        if grad_out.dtype != dst.dtype || out.dtype != dst.dtype || src.dtype != dst.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: dtype mismatch grad_out={}, out={}, dst={}, src={}",
                grad_out.dtype, out.dtype, dst.dtype, src.dtype
            )));
        }
        if grad_out.shape != dst.shape || out.shape != dst.shape {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: grad_out ({}) and out ({}) must match dst ({})",
                grad_out.shape, out.shape, dst.shape
            )));
        }
        let mut dtype_code = cuda_float_dtype_code(dst.dtype)?;
        let mut idx_is_i64 = index_is_i64(index.dtype, OP, "index")?;

        let rank = dst.shape.rank();
        if index.shape.rank() != rank || src.shape.rank() != rank {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: rank mismatch dst={}, index={}, src={}",
                dst.shape, index.shape, src.shape
            )));
        }
        if rank == 0 {
            if dim != 0 {
                return Err(FireError::InvalidArgument(format!(
                    "{OP}: dim {dim} out of range for 0-D scalar"
                )));
            }
        } else if dim >= rank {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: dim {dim} out of range for shape {}",
                dst.shape
            )));
        }
        let dst_dims = dst.shape.dims();
        let idx_dims = index.shape.dims();
        let src_dims = src.shape.dims();
        for d in 0..rank {
            if idx_dims[d] > src_dims[d] {
                return Err(FireError::ShapeMismatch(format!(
                    "{OP}: index dim {d} ({}) exceeds src dim ({})",
                    idx_dims[d], src_dims[d]
                )));
            }
            if d != dim && idx_dims[d] > dst_dims[d] {
                return Err(FireError::ShapeMismatch(format!(
                    "{OP}: index dim {d} ({}) exceeds dst dim ({})",
                    idx_dims[d], dst_dims[d]
                )));
            }
        }

        let (go_buf, go_off_sz) = self.ensure_contiguous_cuda(grad_out, OP, "grad_out")?;
        let (out_buf, out_off_sz) = self.ensure_contiguous_cuda(out, OP, "out")?;
        let (dst_buf, dst_off_sz) = self.ensure_contiguous_cuda(dst, OP, "dst")?;
        let (idx_buf, idx_off_sz) = self.ensure_contiguous_cuda(index, OP, "index")?;
        let (src_buf, src_off_sz) = self.ensure_contiguous_cuda(src, OP, "src")?;

        let dst_numel = dst.shape.checked_numel()?;
        let src_numel = src.shape.checked_numel()?;
        let idx_numel = index.shape.checked_numel()?;
        let dst_dim_len = if rank == 0 { 1 } else { dst_dims[dim] };
        if dst_dim_len == 0 && idx_numel > 0 {
            return Err(FireError::OutOfBounds(format!(
                "{OP}: non-empty index cannot scatter into zero-sized dimension {dim}"
            )));
        }

        let elem_bytes = dst.dtype.byte_size();
        let mut grad_dst = self
            .pool
            .alloc_zeroed(checked_elem_bytes(dst_numel, elem_bytes, OP, "grad_dst")?)?;
        let mut grad_src = self
            .pool
            .alloc_zeroed(checked_elem_bytes(src_numel, elem_bytes, OP, "grad_src")?)?;
        if dst_numel == 0 {
            return Ok((grad_dst, grad_src));
        }

        let dst_slices = dst_dims
            .iter()
            .enumerate()
            .filter(|&(d, _)| d != dim)
            .try_fold(1usize, |acc, (_, &sz)| acc.checked_mul(sz))
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: dst_slices overflow")))?;

        let meta_buf = if rank > 0 {
            let dst_st = Strides::contiguous(dst.shape);
            let idx_st = Strides::contiguous(index.shape);
            let src_st = Strides::contiguous(src.shape);
            let mut meta = Vec::with_capacity(rank.saturating_mul(5));
            for &d in dst_dims {
                meta.push(checked_u64(d, OP, "dst_dim")?);
            }
            for &s in dst_st.as_slice() {
                meta.push(checked_u64(s, OP, "dst_stride")?);
            }
            for &d in idx_dims {
                meta.push(checked_u64(d, OP, "idx_dim")?);
            }
            for &s in idx_st.as_slice() {
                meta.push(checked_u64(s, OP, "idx_stride")?);
            }
            for &s in src_st.as_slice() {
                meta.push(checked_u64(s, OP, "src_stride")?);
            }
            Some(self.pool.alloc_from_bytes(&u64_slice_to_le_bytes(&meta))?)
        } else {
            None
        };

        let counts = self
            .pool
            .alloc_uninit(checked_elem_bytes(dst_numel, 4, OP, "counts")?)?;
        let aux_cnt = self
            .pool
            .alloc_uninit(checked_elem_bytes(dst_numel, 4, OP, "aux_cnt")?)?;
        let nz_prod = self
            .pool
            .alloc_uninit(checked_elem_bytes(dst_numel, 4, OP, "nz_prod")?)?;
        let oob_flag = self.pool.alloc_zeroed(4)?;

        let grid = grid_1d(dst_slices, OP)?;
        let mut go_ptr = go_buf.device_ptr();
        let mut out_ptr = out_buf.device_ptr();
        let mut dst_ptr = dst_buf.device_ptr();
        let mut idx_ptr = idx_buf.device_ptr();
        let mut src_ptr = src_buf.device_ptr();
        let mut gd_ptr = grad_dst.device_ptr();
        let mut gs_ptr = grad_src.device_ptr();
        let mut cnt_ptr = counts.device_ptr();
        let mut aux_ptr = aux_cnt.device_ptr();
        let mut nzp_ptr = nz_prod.device_ptr();
        let mut oob_ptr = oob_flag.device_ptr();
        let mut meta_ptr = meta_buf.as_ref().map_or(0u64, CudaBuffer::device_ptr);
        let mut go_off = checked_u64(go_off_sz, OP, "go_off")?;
        let mut out_off = checked_u64(out_off_sz, OP, "out_off")?;
        let mut dst_off = checked_u64(dst_off_sz, OP, "dst_off")?;
        let mut idx_off = checked_u64(idx_off_sz, OP, "idx_off")?;
        let mut src_off = checked_u64(src_off_sz, OP, "src_off")?;
        let mut slices_u64 = checked_u64(dst_slices, OP, "dst_slices")?;
        let mut rank_u32 = checked_u32(rank, OP, "rank")?;
        let mut dim_u32 = checked_u32(dim, OP, "dim")?;
        let mut mode_u32 = mode;
        let mut inc_i32 = i32::from(include_self);
        let mut args = [
            arg_ptr(&mut go_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut dst_ptr),
            arg_ptr(&mut idx_ptr),
            arg_ptr(&mut src_ptr),
            arg_ptr(&mut gd_ptr),
            arg_ptr(&mut gs_ptr),
            arg_ptr(&mut cnt_ptr),
            arg_ptr(&mut aux_ptr),
            arg_ptr(&mut nzp_ptr),
            arg_ptr(&mut oob_ptr),
            arg_ptr(&mut meta_ptr),
            arg_ptr(&mut go_off),
            arg_ptr(&mut out_off),
            arg_ptr(&mut dst_off),
            arg_ptr(&mut idx_off),
            arg_ptr(&mut src_off),
            arg_ptr(&mut slices_u64),
            arg_ptr(&mut rank_u32),
            arg_ptr(&mut dim_u32),
            arg_ptr(&mut mode_u32),
            arg_ptr(&mut inc_i32),
            arg_ptr(&mut idx_is_i64),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: All buffers belong to `self.pool` with checked capacities; `meta_ptr` is only
        // read when `rank > 0`; `args` matches `fire_cuda_wave12_scatter_reduce_bwd` ABI exactly.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_wave12_scatter_reduce_bwd",
                CUDA_WAVE12_SCATTER_REDUCE_BWD_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        self.check_oob_flag(&oob_flag, OP, dst_dim_len)?;
        if is_mock_cuda(self) {
            let sr_mode = decode_scatter_reduce_mode(mode, OP)?;
            let h_go = cuda_view_to_cpu(grad_out)?;
            let h_dst = cuda_view_to_cpu(dst)?;
            let h_out = cuda_view_to_cpu(out)?;
            let h_idx = cuda_view_to_cpu(index)?;
            let h_src = cuda_view_to_cpu(src)?;
            let (cpu_gd, cpu_gs) = run_scatter_reduce_backward(
                cpu_pool(),
                rebind_view(grad_out, &h_go),
                rebind_view(dst, &h_dst),
                rebind_view(out, &h_out),
                dim,
                rebind_view(index, &h_idx),
                rebind_view(src, &h_src),
                sr_mode,
                include_self,
            )?;
            grad_dst.write_from_host_bytes(cpu_gd.as_slice())?;
            grad_src.write_from_host_bytes(cpu_gs.as_slice())?;
        }
        Ok((grad_dst, grad_src))
    }

    /// 12. Ragged `segment_reduce` forward along dim 0 (`mode`: `0=sum, 1=mean, 2=max, 3=min, 4=prod`).
    pub fn run_wave12_segment_reduce_fwd(
        &self,
        data: TensorView<'_>,
        lengths: TensorView<'_>,
        mode: u32,
        initial: Option<f64>,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "run_wave12_segment_reduce_fwd";
        if mode > 4 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: invalid mode {mode} (expected 0=sum, 1=mean, 2=max, 3=min, 4=prod)"
            )));
        }
        let mut dtype_code = cuda_float_dtype_code(data.dtype)?;
        let mut len_is_i64 = index_is_i64(lengths.dtype, OP, "lengths")?;
        if data.shape.rank() == 0 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: data must have rank >= 1, got 0-D scalar"
            )));
        }
        if lengths.shape.rank() != 1 {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: lengths must be 1-D, got {}",
                lengths.shape
            )));
        }
        let dims = data.shape.dims();
        let axis_len = dims[0];
        let inner = dims[1..]
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: inner dimension overflow")))?;
        let num_segs = lengths.shape.dims()[0];
        let out_numel = num_segs
            .checked_mul(inner)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: output numel overflow")))?;

        let (data_buf, data_off_sz) = self.ensure_contiguous_cuda(data, OP, "data")?;
        let (len_buf, len_off_sz) = self.ensure_contiguous_cuda(lengths, OP, "lengths")?;
        let host_lens = validate_host_lengths(
            len_buf.as_buf(),
            len_off_sz,
            num_segs,
            lengths.dtype,
            axis_len,
            OP,
        )?;
        let out_bytes = checked_elem_bytes(out_numel, data.dtype.byte_size(), OP, "out")?;
        let mut out = self.pool.alloc_uninit(out_bytes)?;
        if out_numel == 0 {
            return Ok(out);
        }

        let grid = grid_1d(out_numel, OP)?;
        let mut data_ptr = data_buf.device_ptr();
        let mut len_ptr = len_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut data_off = checked_u64(data_off_sz, OP, "data_off")?;
        let mut len_off = checked_u64(len_off_sz, OP, "len_off")?;
        let mut axis_u64 = checked_u64(axis_len, OP, "axis_len")?;
        let mut segs_u64 = checked_u64(num_segs, OP, "num_segs")?;
        let mut inner_u64 = checked_u64(inner, OP, "inner")?;
        let mut mode_u32 = mode;
        let mut has_init = i32::from(initial.is_some());
        let mut init_f32 = initial.unwrap_or(0.0) as f32;
        let mut args = [
            arg_ptr(&mut data_ptr),
            arg_ptr(&mut len_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut data_off),
            arg_ptr(&mut len_off),
            arg_ptr(&mut axis_u64),
            arg_ptr(&mut segs_u64),
            arg_ptr(&mut inner_u64),
            arg_ptr(&mut mode_u32),
            arg_ptr(&mut has_init),
            arg_ptr(&mut init_f32),
            arg_ptr(&mut len_is_i64),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: All buffers belong to `self.pool` with checked capacities and `args` matches
        // `fire_cuda_wave12_segment_reduce_fwd` ABI exactly.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_wave12_segment_reduce_fwd",
                CUDA_WAVE12_SEGMENT_REDUCE_FWD_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        if is_mock_cuda(self) {
            let seg_mode = decode_segment_reduce_mode(mode, OP)?;
            let h_data = cuda_view_to_cpu(data)?;
            let (_, cpu_out) = run_segment_reduce(
                cpu_pool(),
                rebind_view(data, &h_data),
                &host_lens,
                0,
                seg_mode,
                initial,
            )?;
            out.write_from_host_bytes(cpu_out.as_slice())?;
        }
        Ok(out)
    }

    /// 13. Ragged `segment_reduce` analytical backward along dim 0.
    pub fn run_wave12_segment_reduce_bwd(
        &self,
        grad_out: TensorView<'_>,
        out: TensorView<'_>,
        data: TensorView<'_>,
        lengths: TensorView<'_>,
        mode: u32,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "run_wave12_segment_reduce_bwd";
        if mode > 4 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: invalid mode {mode} (expected 0=sum, 1=mean, 2=max, 3=min, 4=prod)"
            )));
        }
        if grad_out.dtype != data.dtype || out.dtype != data.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: dtype mismatch grad_out={}, out={}, data={}",
                grad_out.dtype, out.dtype, data.dtype
            )));
        }
        let mut dtype_code = cuda_float_dtype_code(data.dtype)?;
        let mut len_is_i64 = index_is_i64(lengths.dtype, OP, "lengths")?;
        if data.shape.rank() == 0 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: data must have rank >= 1, got 0-D scalar"
            )));
        }
        if lengths.shape.rank() != 1 {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: lengths must be 1-D, got {}",
                lengths.shape
            )));
        }
        let dims = data.shape.dims();
        let axis_len = dims[0];
        let inner = dims[1..]
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: inner dimension overflow")))?;
        let num_segs = lengths.shape.dims()[0];
        let seg_numel = num_segs
            .checked_mul(inner)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: segment numel overflow")))?;
        let mut expected_dims = dims.to_vec();
        expected_dims[0] = num_segs;
        let expected_shape = Shape::try_new(&expected_dims)?;
        if grad_out.shape != &expected_shape || out.shape != &expected_shape {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: grad_out ({}) and out ({}) must each match expected shape {expected_shape}",
                grad_out.shape, out.shape
            )));
        }

        let (go_buf, go_off_sz) = self.ensure_contiguous_cuda(grad_out, OP, "grad_out")?;
        let (out_buf, out_off_sz) = self.ensure_contiguous_cuda(out, OP, "out")?;
        let (data_buf, data_off_sz) = self.ensure_contiguous_cuda(data, OP, "data")?;
        let (len_buf, len_off_sz) = self.ensure_contiguous_cuda(lengths, OP, "lengths")?;
        let host_lens = validate_host_lengths(
            len_buf.as_buf(),
            len_off_sz,
            num_segs,
            lengths.dtype,
            axis_len,
            OP,
        )?;

        let data_numel = data.shape.checked_numel()?;
        let mut grad_data = self.pool.alloc_zeroed(checked_elem_bytes(
            data_numel,
            data.dtype.byte_size(),
            OP,
            "grad_data",
        )?)?;
        if data_numel == 0 || seg_numel == 0 {
            return Ok(grad_data);
        }

        let grid = grid_1d(seg_numel, OP)?;
        let mut go_ptr = go_buf.device_ptr();
        let mut out_ptr = out_buf.device_ptr();
        let mut data_ptr = data_buf.device_ptr();
        let mut len_ptr = len_buf.device_ptr();
        let mut gd_ptr = grad_data.device_ptr();
        let mut go_off = checked_u64(go_off_sz, OP, "go_off")?;
        let mut out_off = checked_u64(out_off_sz, OP, "out_off")?;
        let mut data_off = checked_u64(data_off_sz, OP, "data_off")?;
        let mut len_off = checked_u64(len_off_sz, OP, "len_off")?;
        let mut axis_u64 = checked_u64(axis_len, OP, "axis_len")?;
        let mut segs_u64 = checked_u64(num_segs, OP, "num_segs")?;
        let mut inner_u64 = checked_u64(inner, OP, "inner")?;
        let mut mode_u32 = mode;
        let mut args = [
            arg_ptr(&mut go_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut data_ptr),
            arg_ptr(&mut len_ptr),
            arg_ptr(&mut gd_ptr),
            arg_ptr(&mut go_off),
            arg_ptr(&mut out_off),
            arg_ptr(&mut data_off),
            arg_ptr(&mut len_off),
            arg_ptr(&mut axis_u64),
            arg_ptr(&mut segs_u64),
            arg_ptr(&mut inner_u64),
            arg_ptr(&mut mode_u32),
            arg_ptr(&mut len_is_i64),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: All buffers belong to `self.pool` with checked capacities and `args` matches
        // `fire_cuda_wave12_segment_reduce_bwd` ABI exactly.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_wave12_segment_reduce_bwd",
                CUDA_WAVE12_SEGMENT_REDUCE_BWD_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        if is_mock_cuda(self) {
            let seg_mode = decode_segment_reduce_mode(mode, OP)?;
            let h_go = cuda_buf_to_cpu_storage(go_buf.as_buf())?;
            let h_out = cuda_buf_to_cpu_storage(out_buf.as_buf())?;
            let h_data = cuda_view_to_cpu(data)?;
            let seg_st = Strides::contiguous(&expected_shape);
            let v_go = TensorView {
                buf: &h_go,
                shape: &expected_shape,
                strides: &seg_st,
                offset: go_off_sz,
                dtype: grad_out.dtype,
            };
            let v_out = TensorView {
                buf: &h_out,
                shape: &expected_shape,
                strides: &seg_st,
                offset: out_off_sz,
                dtype: out.dtype,
            };
            let cpu_out = run_segment_reduce_backward(
                cpu_pool(),
                v_go,
                rebind_view(data, &h_data),
                v_out,
                &host_lens,
                0,
                seg_mode,
                None,
            )?;
            grad_data.write_from_host_bytes(cpu_out.as_slice())?;
        }
        Ok(grad_data)
    }

    /// 14. Order statistics along `dim` (`mode`: `0=median, 1=quantile, 2=kthvalue, 3=mode`),
    ///     returning `(values [x.dtype], indices [DType::I64])`.
    pub fn run_wave12_order_stats(
        &self,
        x: TensorView<'_>,
        dim: usize,
        mode: u32,
        param: f64,
    ) -> FireResult<(CudaBuffer, CudaBuffer)> {
        const OP: &str = "run_wave12_order_stats";
        if mode > 3 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: invalid mode {mode} (expected 0=median, 1=quantile, 2=kthvalue, 3=mode)"
            )));
        }
        let mut dtype_code = cuda_float_dtype_code(x.dtype)?;
        let (outer, axis_len, inner) = axis_layout(x.shape, dim, OP)?;
        if axis_len == 0 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: cannot compute order statistic on zero-sized dimension {dim} of {}",
                x.shape
            )));
        }
        let _ = checked_u32(axis_len, OP, "axis_len")?;
        if mode == 1 && (!param.is_finite() || !(0.0..=1.0).contains(&param)) {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: quantile q must be in [0.0, 1.0], got {param}"
            )));
        }
        let mut k_idx_u64 = 0u64;
        if mode == 2 {
            if !param.is_finite() || param.fract() != 0.0 || param < 1.0 || param > axis_len as f64
            {
                return Err(FireError::InvalidArgument(format!(
                    "{OP}: kthvalue k ({param}) must be an integer in 1..={axis_len}"
                )));
            }
            let k_usize = param as usize;
            if k_usize == 0 || k_usize > axis_len {
                return Err(FireError::InvalidArgument(format!(
                    "{OP}: kthvalue k ({param}) out of range 1..={axis_len}"
                )));
            }
            k_idx_u64 = checked_u64(k_usize, OP, "k_idx")?;
        }
        let total_slices = outer
            .checked_mul(inner)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: outer*inner overflow")))?;
        let (x_buf, x_off_sz) = self.ensure_contiguous_cuda(x, OP, "x")?;
        if total_slices == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, self.pool.alloc_zeroed(0)?));
        }

        let total_elems = total_slices.checked_mul(axis_len).ok_or_else(|| {
            FireError::InvalidArgument(format!("{OP}: scratch element count overflow"))
        })?;
        let scratch_v =
            self.pool
                .alloc_uninit(checked_elem_bytes(total_elems, 4, OP, "scratch_v")?)?;
        let scratch_i =
            self.pool
                .alloc_uninit(checked_elem_bytes(total_elems, 4, OP, "scratch_i")?)?;
        let mut out_vals = self.pool.alloc_uninit(checked_elem_bytes(
            total_slices,
            x.dtype.byte_size(),
            OP,
            "out_vals",
        )?)?;
        let mut out_indices = self.pool.alloc_uninit(checked_elem_bytes(
            total_slices,
            DType::I64.byte_size(),
            OP,
            "out_indices",
        )?)?;

        let grid = grid_1d(total_slices, OP)?;
        let mut x_ptr = x_buf.device_ptr();
        let mut sv_ptr = scratch_v.device_ptr();
        let mut si_ptr = scratch_i.device_ptr();
        let mut ov_ptr = out_vals.device_ptr();
        let mut oi_ptr = out_indices.device_ptr();
        let mut x_off = checked_u64(x_off_sz, OP, "x_off")?;
        let mut outer_u64 = checked_u64(outer, OP, "outer")?;
        let mut axis_u64 = checked_u64(axis_len, OP, "axis_len")?;
        let mut inner_u64 = checked_u64(inner, OP, "inner")?;
        let mut mode_u32 = mode;
        let mut param_f32 = param as f32;
        let mut args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut sv_ptr),
            arg_ptr(&mut si_ptr),
            arg_ptr(&mut ov_ptr),
            arg_ptr(&mut oi_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut outer_u64),
            arg_ptr(&mut axis_u64),
            arg_ptr(&mut inner_u64),
            arg_ptr(&mut mode_u32),
            arg_ptr(&mut param_f32),
            arg_ptr(&mut k_idx_u64),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: All buffers belong to `self.pool` with checked capacities and `args` matches
        // `fire_cuda_wave12_order_stats` ABI exactly.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_wave12_order_stats",
                CUDA_WAVE12_ORDER_STATS_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        if is_mock_cuda(self) {
            let hx = cuda_view_to_cpu(x)?;
            let vx = rebind_view(x, &hx);
            match mode {
                0 => {
                    let (_, vals, idxs) = run_median_dim(cpu_pool(), vx, dim, false, param != 0.0)?;
                    out_vals.write_from_host_bytes(vals.as_slice())?;
                    out_indices.write_from_host_bytes(idxs.as_slice())?;
                }
                1 => {
                    let (_, vals) = run_quantile_dim(
                        cpu_pool(),
                        vx,
                        &[param],
                        dim,
                        false,
                        QuantileInterp::Linear,
                        false,
                    )?;
                    out_vals.write_from_host_bytes(vals.as_slice())?;
                    let zero_idxs = vec![0u8; out_indices.len()];
                    out_indices.write_from_host_bytes(&zero_idxs)?;
                }
                2 => {
                    let (_, vals, idxs) =
                        run_kthvalue_dim(cpu_pool(), vx, k_idx_u64 as usize, dim, false)?;
                    out_vals.write_from_host_bytes(vals.as_slice())?;
                    out_indices.write_from_host_bytes(idxs.as_slice())?;
                }
                3 => {
                    let (_, vals, idxs) = run_mode_dim(cpu_pool(), vx, dim, false)?;
                    out_vals.write_from_host_bytes(vals.as_slice())?;
                    out_indices.write_from_host_bytes(idxs.as_slice())?;
                }
                other => {
                    return Err(FireError::InvalidArgument(format!(
                        "{OP}: invalid mode {other}"
                    )));
                }
            }
        }
        Ok((out_vals, out_indices))
    }
}
