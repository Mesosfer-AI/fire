//! CUDA `scatter_reduce`, `segment_reduce`, and order-statistics dispatchers.

use fire_types::{DType, FireError, FireResult, Shape, Strides};

use super::super::{
    arg_ptr, checked_elem_bytes, checked_u32, checked_u64, cuda_buf_to_cpu_storage,
    cuda_view_to_cpu, grid_1d_unclamped as grid_1d, is_mock_cuda, u64_slice_to_le_bytes, BLOCK_1D,
};
use super::{axis_layout, index_is_i64, read_host_i64_indices};
use crate::cpu::dropin_ops::{
    run_kthvalue_dim, run_median_dim, run_mode_dim, run_quantile_dim, run_scatter_reduce,
    run_scatter_reduce_backward, run_segment_reduce, run_segment_reduce_backward,
};
use crate::cuda::kernels::cuda_float_dtype_code;
use crate::cuda::kernels_reduce_scatter::{
    CUDA_WAVE12_ORDER_STATS_SRC, CUDA_WAVE12_SCATTER_REDUCE_BWD_SRC,
    CUDA_WAVE12_SCATTER_REDUCE_FWD_SRC, CUDA_WAVE12_SEGMENT_REDUCE_BWD_SRC,
    CUDA_WAVE12_SEGMENT_REDUCE_FWD_SRC,
};
use crate::cuda::pool::CudaBuffer;
use crate::cuda::CudaContext;
use crate::dispatch_dropin::{QuantileInterp, ScatterReduceMode, SegmentReduceMode};
use crate::{cpu_pool, rebind_view, TensorView};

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

impl CudaContext {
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
