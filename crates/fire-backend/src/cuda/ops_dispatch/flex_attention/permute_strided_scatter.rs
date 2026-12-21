//! Shared CUDA Flex/Sparse buffer helpers, channels-last 2D/3D permutation, and
//! `as_strided_scatter` dispatchers.

use fire_types::{DType, FireError, FireResult, Shape, Strides};

use super::super::{
    arg_ptr, checked_elem_bytes, checked_range_bytes, checked_u32, checked_u64,
    ensure_buf_capacity, grid_1d_strided as grid_1d, is_mock_cuda, CudaBufRef, BLOCK_1D,
};
use crate::cuda::async_rt::current_cuda_stream;
use crate::cuda::kernels_flex_sparse::{
    CudaRreluThresholdMode, CUDA_WAVE14_AS_STRIDED_SCATTER_SRC,
    CUDA_WAVE14_CHANNELS_LAST_2D_PERMUTE_SRC, CUDA_WAVE14_CHANNELS_LAST_3D_PERMUTE_SRC,
    CUDA_WAVE14_RRELU_THRESHOLD_F32_SRC,
};
use crate::cuda::pool::CudaBuffer;
use crate::cuda::CudaContext;
use crate::{StorageBuffer, TensorView};

#[inline]
pub(in crate::cuda::ops_dispatch) fn require_f32(
    view: &TensorView<'_>,
    op: &str,
    label: &str,
) -> FireResult<()> {
    if view.dtype != DType::F32 {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: '{label}' must have dtype F32, got {}",
            view.dtype
        )));
    }
    Ok(())
}

#[inline]
pub(in crate::cuda::ops_dispatch) fn require_index_dtype(
    view: &TensorView<'_>,
    op: &str,
    label: &str,
) -> FireResult<bool> {
    match view.dtype {
        DType::I32 => Ok(false),
        DType::I64 => Ok(true),
        other => Err(FireError::DTypeMismatch(format!(
            "{op}: '{label}' must have dtype I32 or I64, got {other}"
        ))),
    }
}

pub(in crate::cuda::ops_dispatch) fn read_f32_slice(
    buf: &CudaBuffer,
    offset: usize,
    count: usize,
) -> FireResult<Vec<f32>> {
    if count == 0 {
        return Ok(Vec::new());
    }
    let bytes = buf.read_to_host_bytes()?;
    let start = offset * 4;
    let end = start + count * 4;
    let slice = bytes.get(start..end).ok_or_else(|| {
        FireError::OutOfBounds(format!(
            "read_f32_slice: range {start}..{end} exceeds {} bytes",
            bytes.len()
        ))
    })?;
    Ok(slice
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect())
}

pub(in crate::cuda::ops_dispatch) fn read_i64_slice(
    buf: &CudaBuffer,
    offset: usize,
    count: usize,
) -> FireResult<Vec<i64>> {
    if count == 0 {
        return Ok(Vec::new());
    }
    let bytes = buf.read_to_host_bytes()?;
    let start = offset * 8;
    let end = start + count * 8;
    let slice = bytes.get(start..end).ok_or_else(|| {
        FireError::OutOfBounds(format!(
            "read_i64_slice: range {start}..{end} exceeds {} bytes",
            bytes.len()
        ))
    })?;
    Ok(slice
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| i64::from_le_bytes(*c))
        .collect())
}

pub(in crate::cuda::ops_dispatch) fn read_idx_as_i64(
    buf: &CudaBuffer,
    offset: usize,
    count: usize,
    is_i64: bool,
) -> FireResult<Vec<i64>> {
    if count == 0 {
        return Ok(Vec::new());
    }
    if is_i64 {
        return read_i64_slice(buf, offset, count);
    }
    let bytes = buf.read_to_host_bytes()?;
    let start = offset * 4;
    let end = start + count * 4;
    let slice = bytes.get(start..end).ok_or_else(|| {
        FireError::OutOfBounds(format!(
            "read_idx_as_i64: range {start}..{end} exceeds {} bytes",
            bytes.len()
        ))
    })?;
    Ok(slice
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| i64::from(i32::from_le_bytes(*c)))
        .collect())
}

pub(in crate::cuda::ops_dispatch) fn f32_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub(in crate::cuda::ops_dispatch) fn i64_to_le_bytes(vals: &[i64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

impl CudaContext {
    #[inline]
    pub(in crate::cuda::ops_dispatch) fn require_cuda_buf_w14<'a>(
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

    pub(in crate::cuda::ops_dispatch) fn ensure_contiguous_cuda_w14<'a>(
        &self,
        view: TensorView<'a>,
        op: &str,
        label: &str,
    ) -> FireResult<(CudaBufRef<'a>, usize)> {
        let buf = self.require_cuda_buf_w14(&view, op, label)?;
        let numel = view.shape.checked_numel()?;
        if view.is_contiguous() {
            if numel > 0 {
                let req =
                    checked_range_bytes(view.offset, numel, view.dtype.byte_size(), op, label)?;
                ensure_buf_capacity(buf, req, op, label)?;
            }
            return Ok((CudaBufRef::Borrowed(buf), view.offset));
        }
        let owned = self.run_contiguous_copy(view)?;
        Ok((CudaBufRef::Owned(owned), 0))
    }

    /// Allocates a zero-initialized FP32 buffer while respecting CUDA Graph capture:
    /// uses `pool.alloc_zeroed` normally, or `pool.alloc_uninit` + on-stream zero kernel when
    /// `current_cuda_stream(self.ordinal).is_capturing()` is `true` so `cuStreamSynchronize` is
    /// never invoked during capture.
    pub(in crate::cuda::ops_dispatch) fn alloc_zeroed_f32_stream_safe(
        &self,
        count: usize,
        op: &str,
    ) -> FireResult<CudaBuffer> {
        let bytes = checked_elem_bytes(count, 4, op, "zeroed_f32")?;
        if bytes == 0 {
            return self.pool.alloc_uninit(0);
        }
        let capturing = current_cuda_stream(self.ordinal).is_capturing();
        if !capturing {
            return self.pool.alloc_zeroed(bytes);
        }
        let buf = self.pool.alloc_uninit(bytes)?;
        let mut null_ptr = 0u64;
        let mut out_ptr = buf.device_ptr();
        let mut zero_off = 0u64;
        let mut n_u64 = checked_u64(count, op, "n")?;
        let mut mode = CudaRreluThresholdMode::ZeroF32.code();
        let mut p0 = 0.0f32;
        let mut p1 = 0.0f32;
        let mut train = 0i32;
        let mut use_noise = 0i32;
        let mut seed = 0u64;
        let mut args = [
            arg_ptr(&mut null_ptr),
            arg_ptr(&mut null_ptr),
            arg_ptr(&mut null_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut zero_off),
            arg_ptr(&mut zero_off),
            arg_ptr(&mut zero_off),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut mode),
            arg_ptr(&mut p0),
            arg_ptr(&mut p1),
            arg_ptr(&mut train),
            arg_ptr(&mut use_noise),
            arg_ptr(&mut seed),
        ];
        // SAFETY: `buf` belongs to `self.pool` with capacity >= `count * 4`; `args` matches
        // `fire_cuda_rrelu_threshold_f32` in `CUDA_WAVE14_RRELU_THRESHOLD_F32_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_rrelu_threshold_f32",
                CUDA_WAVE14_RRELU_THRESHOLD_F32_SRC,
                &[],
                grid_1d(count, op)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        Ok(buf)
    }

    /// Permutes a 4D (`NCHW <-> NHWC`) or 5D (`NCDHW <-> NDHWC`) CUDA tensor of any Fire dtype
    /// using `fire_cuda_channels_last_2d_permute` or `fire_cuda_channels_last_3d_permute`.
    pub fn run_channels_last_permute_cuda(
        &self,
        x: TensorView<'_>,
        to_channels_last: bool,
    ) -> FireResult<(Shape, CudaBuffer)> {
        const OP: &str = "CudaContext::run_channels_last_permute_cuda";
        let rank = x.shape.rank();
        if rank != 4 && rank != 5 {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: expected 4D or 5D tensor, got {}",
                x.shape
            )));
        }
        let dims = x.shape.dims();
        let (out_shape, n, c, d, h, w) = if rank == 4 {
            if to_channels_last {
                let (n, c, h, w) = (dims[0], dims[1], dims[2], dims[3]);
                (Shape::try_new(&[n, h, w, c])?, n, c, 1, h, w)
            } else {
                let (n, h, w, c) = (dims[0], dims[1], dims[2], dims[3]);
                (Shape::try_new(&[n, c, h, w])?, n, c, 1, h, w)
            }
        } else if to_channels_last {
            let (n, c, d, h, w) = (dims[0], dims[1], dims[2], dims[3], dims[4]);
            (Shape::try_new(&[n, d, h, w, c])?, n, c, d, h, w)
        } else {
            let (n, d, h, w, c) = (dims[0], dims[1], dims[2], dims[3], dims[4]);
            (Shape::try_new(&[n, c, d, h, w])?, n, c, d, h, w)
        };

        let elem_bytes = x.dtype.byte_size();
        let numel = x.shape.checked_numel()?;
        let (src_buf, src_off_sz) = self.ensure_contiguous_cuda_w14(x, OP, "x")?;
        let mut dst_buf = self
            .pool
            .alloc_uninit(checked_elem_bytes(numel, elem_bytes, OP, "out")?)?;
        if numel == 0 {
            return Ok((out_shape, dst_buf));
        }

        let mut src_ptr = src_buf.device_ptr();
        let mut dst_ptr = dst_buf.device_ptr();
        let mut src_off = checked_u64(src_off_sz, OP, "src_off")?;
        let mut n_u32 = checked_u32(n, OP, "N")?;
        let mut c_u32 = checked_u32(c, OP, "C")?;
        let mut d_u32 = checked_u32(d, OP, "D")?;
        let mut h_u32 = checked_u32(h, OP, "H")?;
        let mut w_u32 = checked_u32(w, OP, "W")?;
        let mut eb_u32 = checked_u32(elem_bytes, OP, "elem_bytes")?;
        let mut dir_i32 = i32::from(to_channels_last);

        if rank == 4 {
            let mut args = [
                arg_ptr(&mut src_ptr),
                arg_ptr(&mut dst_ptr),
                arg_ptr(&mut src_off),
                arg_ptr(&mut n_u32),
                arg_ptr(&mut c_u32),
                arg_ptr(&mut h_u32),
                arg_ptr(&mut w_u32),
                arg_ptr(&mut eb_u32),
                arg_ptr(&mut dir_i32),
            ];
            // SAFETY: Validated device buffers and ABI matching `fire_cuda_channels_last_2d_permute`.
            unsafe {
                self.launch_cached_kernel(
                    "fire_cuda_channels_last_2d_permute",
                    CUDA_WAVE14_CHANNELS_LAST_2D_PERMUTE_SRC,
                    &[],
                    grid_1d(numel, OP)?,
                    [BLOCK_1D, 1, 1],
                    0,
                    &mut args,
                )?;
            }
        } else {
            let mut args = [
                arg_ptr(&mut src_ptr),
                arg_ptr(&mut dst_ptr),
                arg_ptr(&mut src_off),
                arg_ptr(&mut n_u32),
                arg_ptr(&mut c_u32),
                arg_ptr(&mut d_u32),
                arg_ptr(&mut h_u32),
                arg_ptr(&mut w_u32),
                arg_ptr(&mut eb_u32),
                arg_ptr(&mut dir_i32),
            ];
            // SAFETY: Validated device buffers and ABI matching `fire_cuda_channels_last_3d_permute`.
            unsafe {
                self.launch_cached_kernel(
                    "fire_cuda_channels_last_3d_permute",
                    CUDA_WAVE14_CHANNELS_LAST_3D_PERMUTE_SRC,
                    &[],
                    grid_1d(numel, OP)?,
                    [BLOCK_1D, 1, 1],
                    0,
                    &mut args,
                )?;
            }
        }

        let capturing = current_cuda_stream(self.ordinal).is_capturing();
        if is_mock_cuda(self) && !capturing {
            let src_raw = src_buf.as_buf().read_to_host_bytes()?;
            let mut dst_raw = vec![0u8; numel * elem_bytes];
            for gid in 0..numel {
                let src_elem = if rank == 4 {
                    if to_channels_last {
                        let ci = gid % c;
                        let tmp = gid / c;
                        let wi = tmp % w;
                        let tmp = tmp / w;
                        let hi = tmp % h;
                        let ni = tmp / h;
                        (((ni * c + ci) * h + hi) * w) + wi
                    } else {
                        let wi = gid % w;
                        let tmp = gid / w;
                        let hi = tmp % h;
                        let tmp = tmp / h;
                        let ci = tmp % c;
                        let ni = tmp / c;
                        (((ni * h + hi) * w + wi) * c) + ci
                    }
                } else if to_channels_last {
                    let ci = gid % c;
                    let tmp = gid / c;
                    let wi = tmp % w;
                    let tmp = tmp / w;
                    let hi = tmp % h;
                    let tmp = tmp / h;
                    let di = tmp % d;
                    let ni = tmp / d;
                    ((((ni * c + ci) * d + di) * h + hi) * w) + wi
                } else {
                    let wi = gid % w;
                    let tmp = gid / w;
                    let hi = tmp % h;
                    let tmp = tmp / h;
                    let di = tmp % d;
                    let tmp = tmp / d;
                    let ci = tmp % c;
                    let ni = tmp / c;
                    ((((ni * d + di) * h + hi) * w + wi) * c) + ci
                };
                let sb = (src_off_sz + src_elem) * elem_bytes;
                let db = gid * elem_bytes;
                dst_raw[db..db + elem_bytes].copy_from_slice(&src_raw[sb..sb + elem_bytes]);
            }
            dst_buf.write_from_host_bytes(&dst_raw)?;
        }

        Ok((out_shape, dst_buf))
    }

    /// Clones `base` and scatters `src` into the strided view `(size, stride, storage_offset)`
    /// via `fire_cuda_as_strided_scatter` (arbitrary rank `<= 8`, all 17 dtypes).
    pub fn run_as_strided_scatter_cuda(
        &self,
        base: TensorView<'_>,
        src: TensorView<'_>,
        size: &[usize],
        stride: &[usize],
        storage_offset: usize,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_as_strided_scatter_cuda";
        if base.dtype != src.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: base ({}) and src ({}) dtypes must match",
                base.dtype, src.dtype
            )));
        }
        if size.len() != stride.len() {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: size len ({}) must equal stride len ({})",
                size.len(),
                stride.len()
            )));
        }
        if size.len() > 8 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: rank {} exceeds CUDA kernel limit of 8",
                size.len()
            )));
        }
        if src.shape.dims() != size {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: src shape {} must match size {size:?}",
                src.shape
            )));
        }

        let elem_bytes = base.dtype.byte_size();
        let base_numel = base.shape.checked_numel()?;
        let src_numel = src.shape.checked_numel()?;

        if src_numel > 0 {
            let mut max_pos = storage_offset;
            for (&sz, &st) in size.iter().zip(stride.iter()) {
                if sz > 1 {
                    let span = (sz - 1).checked_mul(st).ok_or_else(|| {
                        FireError::OutOfBounds(format!("{OP}: stride span overflow"))
                    })?;
                    max_pos = max_pos.checked_add(span).ok_or_else(|| {
                        FireError::OutOfBounds(format!("{OP}: target offset overflow"))
                    })?;
                }
            }
            if max_pos >= base_numel {
                return Err(FireError::OutOfBounds(format!(
                    "{OP}: max scattered element index {max_pos} exceeds base numel {base_numel}"
                )));
            }
        }

        let (base_buf, base_off_sz) = self.ensure_contiguous_cuda_w14(base, OP, "base")?;
        let (src_buf, src_off_sz) = self.ensure_contiguous_cuda_w14(src, OP, "src")?;
        let base_bytes = checked_elem_bytes(base_numel, elem_bytes, OP, "dst")?;
        let mut dst_buf = self.pool.alloc_uninit(base_bytes)?;
        if base_numel == 0 {
            return Ok(dst_buf);
        }

        let capturing = current_cuda_stream(self.ordinal).is_capturing();
        // Step 1: Clone `base` into `dst_buf`. Avoid host-syncing D2D copy during graph capture.
        let used_d2d = !capturing && base_off_sz == 0 && base_buf.as_buf().len() == base_bytes;
        if used_d2d {
            dst_buf.copy_from_device(base_buf.as_buf())?;
        } else {
            let mut b_ptr = base_buf.device_ptr();
            let mut d_ptr = dst_buf.device_ptr();
            let mut s_off = checked_u64(base_off_sz, OP, "base_off")?;
            let mut d_off = 0u64;
            let mut d_num = checked_u64(base_numel, OP, "base_numel")?;
            let mut s_num = d_num;
            let mut r1 = 1u32;
            let mut eb = checked_u32(elem_bytes, OP, "elem_bytes")?;
            let mut sz = [d_num, 0, 0, 0, 0, 0, 0, 0];
            let mut st = [1u64, 0, 0, 0, 0, 0, 0, 0];
            let mut ss = [1u64, 0, 0, 0, 0, 0, 0, 0];
            let mut args_cp = [
                arg_ptr(&mut b_ptr),
                arg_ptr(&mut d_ptr),
                arg_ptr(&mut s_off),
                arg_ptr(&mut d_off),
                arg_ptr(&mut d_num),
                arg_ptr(&mut s_num),
                arg_ptr(&mut r1),
                arg_ptr(&mut eb),
                arg_ptr(&mut sz[0]),
                arg_ptr(&mut sz[1]),
                arg_ptr(&mut sz[2]),
                arg_ptr(&mut sz[3]),
                arg_ptr(&mut sz[4]),
                arg_ptr(&mut sz[5]),
                arg_ptr(&mut sz[6]),
                arg_ptr(&mut sz[7]),
                arg_ptr(&mut st[0]),
                arg_ptr(&mut st[1]),
                arg_ptr(&mut st[2]),
                arg_ptr(&mut st[3]),
                arg_ptr(&mut st[4]),
                arg_ptr(&mut st[5]),
                arg_ptr(&mut st[6]),
                arg_ptr(&mut st[7]),
                arg_ptr(&mut ss[0]),
                arg_ptr(&mut ss[1]),
                arg_ptr(&mut ss[2]),
                arg_ptr(&mut ss[3]),
                arg_ptr(&mut ss[4]),
                arg_ptr(&mut ss[5]),
                arg_ptr(&mut ss[6]),
                arg_ptr(&mut ss[7]),
            ];
            // SAFETY: Validated device buffers and ABI matching `fire_cuda_as_strided_scatter`.
            unsafe {
                self.launch_cached_kernel(
                    "fire_cuda_as_strided_scatter",
                    CUDA_WAVE14_AS_STRIDED_SCATTER_SRC,
                    &[],
                    grid_1d(base_numel, OP)?,
                    [BLOCK_1D, 1, 1],
                    0,
                    &mut args_cp,
                )?;
            }
        }

        if src_numel == 0 {
            if is_mock_cuda(self) && !capturing && !used_d2d {
                let raw = base_buf.as_buf().read_to_host_bytes()?;
                let start = base_off_sz * elem_bytes;
                dst_buf.write_from_host_bytes(&raw[start..start + base_bytes])?;
            }
            return Ok(dst_buf);
        }

        let src_contig_strides = Strides::contiguous(src.shape);
        let mut sz_arr = [0u64; 8];
        let mut ds_arr = [0u64; 8];
        let mut ss_arr = [0u64; 8];
        for i in 0..size.len() {
            sz_arr[i] = checked_u64(size[i], OP, "size")?;
            ds_arr[i] = checked_u64(stride[i], OP, "stride")?;
            ss_arr[i] = checked_u64(src_contig_strides.as_slice()[i], OP, "src_stride")?;
        }

        let mut s_ptr = src_buf.device_ptr();
        let mut d_ptr = dst_buf.device_ptr();
        let mut s_off = checked_u64(src_off_sz, OP, "src_off")?;
        let mut d_off = checked_u64(storage_offset, OP, "dst_off")?;
        let mut d_num = checked_u64(base_numel, OP, "dst_numel")?;
        let mut s_num = checked_u64(src_numel, OP, "src_numel")?;
        let mut rank_u32 = checked_u32(size.len(), OP, "rank")?;
        let mut eb_u32 = checked_u32(elem_bytes, OP, "elem_bytes")?;

        let mut args = [
            arg_ptr(&mut s_ptr),
            arg_ptr(&mut d_ptr),
            arg_ptr(&mut s_off),
            arg_ptr(&mut d_off),
            arg_ptr(&mut d_num),
            arg_ptr(&mut s_num),
            arg_ptr(&mut rank_u32),
            arg_ptr(&mut eb_u32),
            arg_ptr(&mut sz_arr[0]),
            arg_ptr(&mut sz_arr[1]),
            arg_ptr(&mut sz_arr[2]),
            arg_ptr(&mut sz_arr[3]),
            arg_ptr(&mut sz_arr[4]),
            arg_ptr(&mut sz_arr[5]),
            arg_ptr(&mut sz_arr[6]),
            arg_ptr(&mut sz_arr[7]),
            arg_ptr(&mut ds_arr[0]),
            arg_ptr(&mut ds_arr[1]),
            arg_ptr(&mut ds_arr[2]),
            arg_ptr(&mut ds_arr[3]),
            arg_ptr(&mut ds_arr[4]),
            arg_ptr(&mut ds_arr[5]),
            arg_ptr(&mut ds_arr[6]),
            arg_ptr(&mut ds_arr[7]),
            arg_ptr(&mut ss_arr[0]),
            arg_ptr(&mut ss_arr[1]),
            arg_ptr(&mut ss_arr[2]),
            arg_ptr(&mut ss_arr[3]),
            arg_ptr(&mut ss_arr[4]),
            arg_ptr(&mut ss_arr[5]),
            arg_ptr(&mut ss_arr[6]),
            arg_ptr(&mut ss_arr[7]),
        ];

        // SAFETY: Validated device buffers and ABI matching `fire_cuda_as_strided_scatter`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_as_strided_scatter",
                CUDA_WAVE14_AS_STRIDED_SCATTER_SRC,
                &[],
                grid_1d(src_numel, OP)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_cuda(self) && !capturing {
            let base_raw = base_buf.as_buf().read_to_host_bytes()?;
            let src_raw = src_buf.as_buf().read_to_host_bytes()?;
            let b_start = base_off_sz * elem_bytes;
            let mut dst_raw = base_raw[b_start..b_start + base_bytes].to_vec();
            for gid in 0..src_numel {
                let mut tmp = gid;
                let mut d_pos = storage_offset;
                let mut s_pos = src_off_sz;
                for d in (0..size.len()).rev() {
                    let coord = tmp % size[d];
                    tmp /= size[d];
                    d_pos += coord * stride[d];
                    s_pos += coord * src_contig_strides.as_slice()[d];
                }
                let db = d_pos * elem_bytes;
                let sb = s_pos * elem_bytes;
                dst_raw[db..db + elem_bytes].copy_from_slice(&src_raw[sb..sb + elem_bytes]);
            }
            dst_buf.write_from_host_bytes(&dst_raw)?;
        }

        Ok(dst_buf)
    }
}
