//! Pointwise broadcast binary, linear interpolation, AdamW single/multi-tensor optimizers,
//! clamp, strided in-place mutators (`fill`, `copy_into`, `axpy`), and FP16 logit softcap.

use fire_types::{DType, FireError, FireResult, Shape, Strides};

use super::{
    arg_ptr, checked_elem_bytes, checked_range_bytes, checked_u32, checked_u64,
    ensure_buf_capacity, grid_1d_strided, CudaBufRef, BLOCK_1D, MAX_GRID_X, MAX_RANK,
};
use crate::cpu::elementwise::quantize_bound_f64;
use crate::cuda::kernels::cuda_binary_op_code;
use crate::cuda::kernels_nanochat::{
    cuda_nanochat_binary_dtype_code, cuda_nanochat_float_dtype_code, encode_fill_pattern_16,
    Broadcast2Meta, Broadcast3Meta, FireAdamwBatch, Strided1Meta, ADAMW_MULTI_MAX_BATCH,
    CUDA_NANOCHAT_ADAMW_F32_MULTI_SRC, CUDA_NANOCHAT_ADAMW_F32_SRC, CUDA_NANOCHAT_AXPY_STRIDED_SRC,
    CUDA_NANOCHAT_BINARY_BROADCAST_SRC, CUDA_NANOCHAT_CLAMP_BWD_SRC, CUDA_NANOCHAT_CLAMP_SRC,
    CUDA_NANOCHAT_COPY_INTO_STRIDED_SRC, CUDA_NANOCHAT_FILL_STRIDED_SRC,
    CUDA_NANOCHAT_LERP_SCALAR_SRC, CUDA_NANOCHAT_LERP_TENSOR_SRC,
};
use crate::cuda::nvrtc::PtxCacheHit;
use crate::cuda::pool::CudaBuffer;
use crate::cuda::CudaContext;
use crate::{BinaryOp, StorageBuffer, TensorView};

#[path = "../softcap.rs"]
mod softcap;

const ADAMW_MULTI_ELEMS_PER_BLOCK: usize = (BLOCK_1D as usize) * 8;
const ADAMW_MULTI_MAX_BLOCKS: u64 = 65_535 * 1024;

pub(crate) struct CudaAdamwF32MultiItem<'a> {
    pub(crate) param: &'a mut CudaBuffer,
    pub(crate) grad: &'a CudaBuffer,
    pub(crate) first: &'a mut CudaBuffer,
    pub(crate) second: &'a mut CudaBuffer,
    pub(crate) dtypes: [DType; 4],
    pub(crate) numel: usize,
    pub(crate) coefficients: [f32; 7],
}

#[inline]
pub(super) fn checked_i64_from_isize(val: isize, op: &str, name: &str) -> FireResult<i64> {
    i64::try_from(val)
        .map_err(|_| FireError::InvalidArgument(format!("{op}: {name} ({val}) overflows i64")))
}

#[inline]
pub(super) fn grid_rows_strided(rows: usize, op: &str) -> FireResult<[u32; 3]> {
    let blocks = rows.clamp(1, MAX_GRID_X);
    let gx = u32::try_from(blocks).map_err(|_| {
        FireError::InvalidArgument(format!("{op}: row grid dimension {blocks} overflows u32"))
    })?;
    Ok([gx, 1, 1])
}

pub(super) fn checked_shape_numel(dims: &[usize], op: &str) -> FireResult<usize> {
    dims.iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| {
            FireError::InvalidArgument(format!("{op}: output shape numel overflows usize"))
        })
}

pub(super) fn validate_signed_strided_bounds(
    buf: &CudaBuffer,
    offset: usize,
    dims: &[usize],
    strides: &[isize],
    elem_bytes: usize,
    op: &str,
    label: &str,
) -> FireResult<()> {
    if dims.len() != strides.len() {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: '{label}' rank {} does not match strides len {}",
            dims.len(),
            strides.len()
        )));
    }
    let numel = checked_shape_numel(dims, op)?;
    if numel == 0 {
        return Ok(());
    }
    let base = i128::try_from(offset).map_err(|_| {
        FireError::OutOfBounds(format!("{op}: '{label}' offset {offset} overflows i128"))
    })?;
    let mut min_elem = base;
    let mut max_elem = base;
    for (&d, &s) in dims.iter().zip(strides.iter()) {
        if d > 1 {
            let span = (s as i128)
                .checked_mul(i128::try_from(d - 1).map_err(|_| {
                    FireError::OutOfBounds(format!("{op}: '{label}' dim {d} overflows i128"))
                })?)
                .ok_or_else(|| {
                    FireError::OutOfBounds(format!("{op}: '{label}' stride span overflow"))
                })?;
            if span >= 0 {
                max_elem = max_elem.checked_add(span).ok_or_else(|| {
                    FireError::OutOfBounds(format!("{op}: '{label}' max element offset overflow"))
                })?;
            } else {
                min_elem = min_elem.checked_add(span).ok_or_else(|| {
                    FireError::OutOfBounds(format!("{op}: '{label}' min element offset overflow"))
                })?;
            }
        }
    }
    if min_elem < 0 {
        return Err(FireError::OutOfBounds(format!(
            "{op}: '{label}' negative effective element index {min_elem}"
        )));
    }
    let req_elems = usize::try_from(max_elem.checked_add(1).ok_or_else(|| {
        FireError::OutOfBounds(format!("{op}: '{label}' required element count overflow"))
    })?)
    .map_err(|_| {
        FireError::OutOfBounds(format!(
            "{op}: '{label}' required element count overflows usize"
        ))
    })?;
    let req_bytes = checked_elem_bytes(req_elems, elem_bytes, op, label)?;
    ensure_buf_capacity(buf, req_bytes, op, label)
}

pub(super) fn usize_strides_to_isize(
    strides: &[usize],
    op: &str,
    label: &str,
) -> FireResult<Vec<isize>> {
    let mut out = Vec::with_capacity(strides.len());
    for &s in strides {
        out.push(isize::try_from(s).map_err(|_| {
            FireError::InvalidArgument(format!("{op}: '{label}' stride {s} overflows isize"))
        })?);
    }
    Ok(out)
}

pub(super) fn fast_stack_indexing() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var_os("FIRE_CUDA_STACK_INDEXING").as_deref() != Some(std::ffi::OsStr::new("0"))
    })
}

pub(super) fn pack_broadcast2_meta(
    dims: &[usize],
    sa: &[isize],
    sb: &[isize],
    op: &str,
) -> FireResult<Broadcast2Meta> {
    let rank = dims.len();
    if rank > MAX_RANK {
        return Err(FireError::InvalidArgument(format!(
            "{op}: supports rank <= {MAX_RANK}, got {rank}"
        )));
    }
    if sa.len() != rank || sb.len() != rank {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: rank {rank} does not match stride lengths ({}, {})",
            sa.len(),
            sb.len()
        )));
    }
    let mut meta = Broadcast2Meta {
        dims: [1; 8],
        sa: [0; 8],
        sb: [0; 8],
        rank: checked_u32(rank, op, "rank")?,
        scale_layout: 0,
    };
    for i in 0..rank {
        meta.dims[i] = checked_u64(dims[i], op, "dim")?;
        meta.sa[i] = checked_i64_from_isize(sa[i], op, "a_stride")?;
        meta.sb[i] = checked_i64_from_isize(sb[i], op, "b_stride")?;
    }
    Ok(meta)
}

pub(super) fn pack_broadcast3_meta(
    dims: &[usize],
    sa: &[isize],
    sb: &[isize],
    sc: &[isize],
    op: &str,
) -> FireResult<Broadcast3Meta> {
    let rank = dims.len();
    if rank > MAX_RANK {
        return Err(FireError::InvalidArgument(format!(
            "{op}: supports rank <= {MAX_RANK}, got {rank}"
        )));
    }
    if sa.len() != rank || sb.len() != rank || sc.len() != rank {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: rank {rank} does not match stride lengths ({}, {}, {})",
            sa.len(),
            sb.len(),
            sc.len()
        )));
    }
    let mut meta = Broadcast3Meta {
        dims: [1; 8],
        sa: [0; 8],
        sb: [0; 8],
        sc: [0; 8],
        rank: checked_u32(rank, op, "rank")?,
        _pad: 0,
    };
    for i in 0..rank {
        meta.dims[i] = checked_u64(dims[i], op, "dim")?;
        meta.sa[i] = checked_i64_from_isize(sa[i], op, "a_stride")?;
        meta.sb[i] = checked_i64_from_isize(sb[i], op, "b_stride")?;
        meta.sc[i] = checked_i64_from_isize(sc[i], op, "c_stride")?;
    }
    Ok(meta)
}

pub(super) fn pack_strided1_meta(
    dims: &[usize],
    strides: &[isize],
    op: &str,
) -> FireResult<Strided1Meta> {
    let rank = dims.len();
    if rank > MAX_RANK {
        return Err(FireError::InvalidArgument(format!(
            "{op}: supports rank <= {MAX_RANK}, got {rank}"
        )));
    }
    if strides.len() != rank {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: rank {rank} does not match strides len {}",
            strides.len()
        )));
    }
    let mut meta = Strided1Meta {
        dims: [1; 8],
        strides: [0; 8],
        rank: checked_u32(rank, op, "rank")?,
        _pad: 0,
    };
    for i in 0..rank {
        meta.dims[i] = checked_u64(dims[i], op, "dim")?;
        meta.strides[i] = checked_i64_from_isize(strides[i], op, "stride")?;
    }
    Ok(meta)
}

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

pub(super) fn read_err_flag(err_buf: &CudaBuffer) -> FireResult<bool> {
    let raw = err_buf.read_to_host_bytes()?;
    Ok(raw.len() >= 4 && u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) != 0)
}

impl CudaContext {
    #[inline]
    pub(super) fn ensure_pool_nc(&self, buf: &CudaBuffer, op: &str, label: &str) -> FireResult<()> {
        if !buf.belongs_to_pool(&self.pool) {
            return Err(FireError::DeviceMismatch(format!(
                "{op}: buffer '{label}' (cuda:{}) does not belong to cuda:{}'s pool/context",
                buf.ordinal(),
                self.ordinal
            )));
        }
        Ok(())
    }

    #[inline]
    pub(super) fn require_cuda_buf_nc<'a>(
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
        self.ensure_pool_nc(buf, op, label)?;
        Ok(buf)
    }

    pub(super) fn ensure_contiguous_cuda_nc<'a>(
        &self,
        view: TensorView<'a>,
        op: &str,
        label: &str,
    ) -> FireResult<(CudaBufRef<'a>, usize)> {
        let buf = self.require_cuda_buf_nc(&view, op, label)?;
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

    pub(super) fn cast_f32_buf_on_device_nc(
        &self,
        buf: CudaBuffer,
        numel: usize,
        dst_dtype: DType,
    ) -> FireResult<CudaBuffer> {
        if dst_dtype == DType::F32 {
            return Ok(buf);
        }
        let sh = Shape::new(&[numel]);
        let st = Strides::contiguous(&sh);
        let sb = StorageBuffer::Cuda(buf);
        let view = TensorView {
            buf: &sb,
            shape: &sh,
            strides: &st,
            offset: 0,
            dtype: DType::F32,
        };
        self.run_cast_dtype(view, dst_dtype)
    }

    // 1. Broadcast Binary (`launch_binary_broadcast`, `run_binary_broadcast`)

    /// Launches `fire_cuda_binary_broadcast` for up-to-8D strided/broadcast binary operations
    /// across `F32`/`F16`/`BF16` and all 8 integer dtypes (`I8..U64`).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_binary_broadcast(
        &self,
        a: &CudaBuffer,
        b: &CudaBuffer,
        out: &mut CudaBuffer,
        a_offset: usize,
        b_offset: usize,
        out_shape: &[usize],
        a_strides: &[isize],
        b_strides: &[isize],
        op: BinaryOp,
        dtype: DType,
    ) -> FireResult<PtxCacheHit> {
        const OP: &str = "CudaContext::launch_binary_broadcast";
        self.ensure_pool_nc(a, OP, "a")?;
        self.ensure_pool_nc(b, OP, "b")?;
        self.ensure_pool_nc(out, OP, "out")?;
        let mut dt17 = cuda_nanochat_binary_dtype_code(dtype)?;
        let mut meta = pack_broadcast2_meta(out_shape, a_strides, b_strides, OP)?;
        let elem_bytes = dtype.byte_size();
        let numel = checked_shape_numel(out_shape, OP)?;

        validate_signed_strided_bounds(a, a_offset, out_shape, a_strides, elem_bytes, OP, "a")?;
        validate_signed_strided_bounds(b, b_offset, out_shape, b_strides, elem_bytes, OP, "b")?;
        if dtype == DType::F32
            && numel > 0
            && u32::try_from(numel).is_ok()
            && out_shape.len() == 3
            && fast_stack_indexing()
        {
            let rows = out_shape[1] as isize;
            let cols = out_shape[2] as isize;
            if a_strides == [rows * cols, cols, 1] {
                meta.scale_layout = match b_strides {
                    [1, 0, 0] => 1,
                    [stride, 1, 0] if *stride == rows => 2,
                    [stride, 0, 1] if *stride == cols => 3,
                    _ => 0,
                };
            }
        }
        ensure_buf_capacity(
            out,
            checked_elem_bytes(numel, elem_bytes, OP, "out")?,
            OP,
            "out",
        )?;

        if numel == 0 {
            return Ok(PtxCacheHit::Memory);
        }

        let grid = grid_1d_strided(numel, OP)?;
        let mut a_ptr = a.device_ptr();
        let mut b_ptr = b.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut a_off = checked_u64(a_offset, OP, "a_offset")?;
        let mut b_off = checked_u64(b_offset, OP, "b_offset")?;
        let mut n_u64 = checked_u64(numel, OP, "n")?;
        let mut op_code = cuda_binary_op_code(op);

        let mut args = [
            arg_ptr(&mut a_ptr),
            arg_ptr(&mut b_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut a_off),
            arg_ptr(&mut b_off),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut meta),
            arg_ptr(&mut op_code),
            arg_ptr(&mut dt17),
        ];
        // SAFETY: All buffers belong to `self.pool` with validated capacities; `args` matches
        // `fire_cuda_binary_broadcast` in `CUDA_NANOCHAT_BINARY_BROADCAST_SRC` exact ABI.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_binary_broadcast",
                CUDA_NANOCHAT_BINARY_BROADCAST_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )
        }
    }

    /// High-level `TensorView` wrapper for native broadcast binary on CUDA (`F32`/`F16`/`BF16`
    /// and all 8 integer dtypes `I8..U64`, rank <= 8).
    pub fn run_binary_broadcast(
        &self,
        op: BinaryOp,
        a: TensorView<'_>,
        b: TensorView<'_>,
        out_shape: &Shape,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_binary_broadcast";
        if a.dtype != b.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: dtype mismatch {} vs {}",
                a.dtype, b.dtype
            )));
        }
        let a_buf = self.require_cuda_buf_nc(&a, OP, "a")?;
        let b_buf = self.require_cuda_buf_nc(&b, OP, "b")?;
        let a_exp = a.strides.expand(a.shape, out_shape)?;
        let b_exp = b.strides.expand(b.shape, out_shape)?;
        let a_st = usize_strides_to_isize(a_exp.as_slice(), OP, "a_strides")?;
        let b_st = usize_strides_to_isize(b_exp.as_slice(), OP, "b_strides")?;
        let numel = out_shape.checked_numel()?;
        // Keep scalar broadcasts on contiguous tensors linear, including logit softcap
        // and its gradient. This avoids a division and remainder per axis per element.
        let flat = [numel];
        let can_flatten = (2..=MAX_RANK).contains(&out_shape.rank());
        let (dims, a_st, b_st): (&[usize], &[isize], &[isize]) = if can_flatten
            && a.shape == out_shape
            && a.is_contiguous()
            && b.shape.numel() == 1
        {
            (&flat, &[1], &[0])
        } else if can_flatten && b.shape == out_shape && b.is_contiguous() && a.shape.numel() == 1 {
            (&flat, &[0], &[1])
        } else {
            (out_shape.dims(), &a_st, &b_st)
        };
        let out_bytes = checked_elem_bytes(numel, a.dtype.byte_size(), OP, "out")?;
        let mut out = self.pool.alloc_uninit(out_bytes)?;
        self.launch_binary_broadcast(
            a_buf, b_buf, &mut out, a.offset, b.offset, dims, a_st, b_st, op, a.dtype,
        )?;
        Ok(out)
    }

    // 2. Broadcast Lerp (`lerp_scalar`, `lerp_tensor`)

    /// Launches `fire_cuda_lerp_scalar` for up-to-8D broadcast `lerp(start, end, weight)` across
    /// `F32`/`F16`/`BF16`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_lerp_scalar(
        &self,
        start: &CudaBuffer,
        end: &CudaBuffer,
        out: &mut CudaBuffer,
        start_offset: usize,
        end_offset: usize,
        out_shape: &[usize],
        start_strides: &[isize],
        end_strides: &[isize],
        weight: f32,
        dtype: DType,
    ) -> FireResult<PtxCacheHit> {
        const OP: &str = "CudaContext::launch_lerp_scalar";
        self.ensure_pool_nc(start, OP, "start")?;
        self.ensure_pool_nc(end, OP, "end")?;
        self.ensure_pool_nc(out, OP, "out")?;
        let mut dtype_code = cuda_nanochat_float_dtype_code(dtype)?;
        let mut meta = pack_broadcast2_meta(out_shape, start_strides, end_strides, OP)?;
        let elem_bytes = dtype.byte_size();
        let numel = checked_shape_numel(out_shape, OP)?;

        validate_signed_strided_bounds(
            start,
            start_offset,
            out_shape,
            start_strides,
            elem_bytes,
            OP,
            "start",
        )?;
        validate_signed_strided_bounds(
            end,
            end_offset,
            out_shape,
            end_strides,
            elem_bytes,
            OP,
            "end",
        )?;
        ensure_buf_capacity(
            out,
            checked_elem_bytes(numel, elem_bytes, OP, "out")?,
            OP,
            "out",
        )?;

        if numel == 0 {
            return Ok(PtxCacheHit::Memory);
        }

        let grid = grid_1d_strided(numel, OP)?;
        let mut s_ptr = start.device_ptr();
        let mut e_ptr = end.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut s_off = checked_u64(start_offset, OP, "start_offset")?;
        let mut e_off = checked_u64(end_offset, OP, "end_offset")?;
        let mut n_u64 = checked_u64(numel, OP, "n")?;
        let mut w_f32 = weight;

        let mut args = [
            arg_ptr(&mut s_ptr),
            arg_ptr(&mut e_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut s_off),
            arg_ptr(&mut e_off),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut meta),
            arg_ptr(&mut w_f32),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: All buffers belong to `self.pool` with validated capacities; `args` matches
        // `fire_cuda_lerp_scalar` in `CUDA_NANOCHAT_LERP_SCALAR_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_lerp_scalar",
                CUDA_NANOCHAT_LERP_SCALAR_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )
        }
    }

    /// Runs broadcast `lerp(start, end, weight_scalar)` natively on CUDA (`F32`/`F16`/`BF16`,
    /// rank <= 8).
    pub fn run_lerp_scalar(
        &self,
        start: TensorView<'_>,
        end: TensorView<'_>,
        weight: f32,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_lerp_scalar";
        if start.dtype != end.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: dtype mismatch {} vs {}",
                start.dtype, end.dtype
            )));
        }
        let s_buf = self.require_cuda_buf_nc(&start, OP, "start")?;
        let e_buf = self.require_cuda_buf_nc(&end, OP, "end")?;
        let out_shape = Shape::broadcast(start.shape, end.shape)?;
        let s_exp = start.strides.expand(start.shape, &out_shape)?;
        let e_exp = end.strides.expand(end.shape, &out_shape)?;
        let s_st = usize_strides_to_isize(s_exp.as_slice(), OP, "start_strides")?;
        let e_st = usize_strides_to_isize(e_exp.as_slice(), OP, "end_strides")?;
        let numel = out_shape.checked_numel()?;
        let out_bytes = checked_elem_bytes(numel, start.dtype.byte_size(), OP, "out")?;
        let mut out = self.pool.alloc_uninit(out_bytes)?;
        self.launch_lerp_scalar(
            s_buf,
            e_buf,
            &mut out,
            start.offset,
            end.offset,
            out_shape.dims(),
            &s_st,
            &e_st,
            weight,
            start.dtype,
        )?;
        Ok(out)
    }

    /// Interpolates a contiguous destination in place using a separate contiguous source.
    pub(crate) fn launch_lerp_scalar_inplace(
        &self,
        dst: &mut CudaBuffer,
        dst_offset: usize,
        end: TensorView<'_>,
        weight: f32,
    ) -> FireResult<PtxCacheHit> {
        const OP: &str = "CudaContext::launch_lerp_scalar_inplace";
        self.ensure_pool_nc(dst, OP, "dst")?;
        let src = self.require_cuda_buf_nc(&end, OP, "end")?;
        let numel = end.shape.checked_numel()?;
        if numel == 0 {
            return Ok(PtxCacheHit::Memory);
        }
        if !end.is_contiguous() || src.device_ptr() == dst.device_ptr() {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: end must be contiguous and use separate storage"
            )));
        }
        let elem_bytes = end.dtype.byte_size();
        ensure_buf_capacity(
            dst,
            checked_range_bytes(dst_offset, numel, elem_bytes, OP, "dst")?,
            OP,
            "dst",
        )?;
        ensure_buf_capacity(
            src,
            checked_range_bytes(end.offset, numel, elem_bytes, OP, "end")?,
            OP,
            "end",
        )?;
        let grid = grid_1d_strided(numel, OP)?;
        let mut dst_ptr = dst.device_ptr();
        let mut end_ptr = src.device_ptr();
        let mut dst_off = checked_u64(dst_offset, OP, "dst_offset")?;
        let mut end_off = checked_u64(end.offset, OP, "end_offset")?;
        let mut n = checked_u64(numel, OP, "n")?;
        let mut w = weight;
        let mut dtype = cuda_nanochat_float_dtype_code(end.dtype)?;
        let mut args = [
            arg_ptr(&mut dst_ptr),
            arg_ptr(&mut end_ptr),
            arg_ptr(&mut dst_off),
            arg_ptr(&mut end_off),
            arg_ptr(&mut n),
            arg_ptr(&mut w),
            arg_ptr(&mut dtype),
        ];
        // SAFETY: The distinct device allocations and both contiguous ranges were validated.
        // The arguments match `fire_cuda_lerp_scalar_inplace` in `CUDA_NANOCHAT_LERP_SCALAR_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_lerp_scalar_inplace",
                CUDA_NANOCHAT_LERP_SCALAR_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )
        }
    }

    /// Updates separate dense CUDA `F32`/`F16`/`BF16` parameter and moment buffers in one kernel.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_adamw_f32_step(
        &self,
        param: &mut CudaBuffer,
        grad: &CudaBuffer,
        first: &mut CudaBuffer,
        second: &mut CudaBuffer,
        dtypes: [DType; 4],
        numel: usize,
        coefficients: [f32; 6],
    ) -> FireResult<PtxCacheHit> {
        const OP: &str = "CudaContext::launch_adamw_f32_step";
        let mut param_dt = cuda_nanochat_float_dtype_code(dtypes[0])?;
        let mut grad_dt = cuda_nanochat_float_dtype_code(dtypes[1])?;
        let mut first_dt = cuda_nanochat_float_dtype_code(dtypes[2])?;
        let mut second_dt = cuda_nanochat_float_dtype_code(dtypes[3])?;
        for ((buf, dt), label) in [
            ((&*param, dtypes[0]), "param"),
            ((grad, dtypes[1]), "grad"),
            ((&*first, dtypes[2]), "first"),
            ((&*second, dtypes[3]), "second"),
        ] {
            self.ensure_pool_nc(buf, OP, label)?;
            let required = checked_elem_bytes(numel, dt.byte_size(), OP, label)?;
            ensure_buf_capacity(buf, required, OP, label)?;
        }
        if coefficients.iter().any(|x| !x.is_finite())
            || coefficients[3] <= 0.0
            || coefficients[4] < 0.0
        {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: coefficients must be finite, with positive bias correction and nonnegative epsilon"
            )));
        }
        if numel == 0 {
            return Ok(PtxCacheHit::Memory);
        }
        let ptrs = [
            param.device_ptr(),
            grad.device_ptr(),
            first.device_ptr(),
            second.device_ptr(),
        ];
        let mut sorted = ptrs;
        sorted.sort_unstable();
        if sorted.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: buffers must be distinct"
            )));
        }
        let [mut param_ptr, mut grad_ptr, mut first_ptr, mut second_ptr] = ptrs;
        let aligned16 = ((param_ptr | grad_ptr | first_ptr | second_ptr) & 15) == 0;
        let vec: usize = if aligned16 && (param_dt | grad_dt | first_dt | second_dt) == 0 {
            4
        } else if aligned16
            && matches!(param_dt, 1 | 2)
            && matches!(first_dt, 1 | 2)
            && matches!(second_dt, 1 | 2)
            && matches!(grad_dt, 0..=2)
        {
            8
        } else {
            1
        };
        let grid = grid_1d_strided(numel.div_ceil(vec), OP)?;
        let mut n = checked_u64(numel, OP, "numel")?;
        let [mut decay, mut first_weight, mut second_weight, mut bias2, mut epsilon, mut negative_step_size] =
            coefficients;
        let mut args = [
            arg_ptr(&mut param_ptr),
            arg_ptr(&mut grad_ptr),
            arg_ptr(&mut first_ptr),
            arg_ptr(&mut second_ptr),
            arg_ptr(&mut n),
            arg_ptr(&mut decay),
            arg_ptr(&mut first_weight),
            arg_ptr(&mut second_weight),
            arg_ptr(&mut bias2),
            arg_ptr(&mut epsilon),
            arg_ptr(&mut negative_step_size),
            arg_ptr(&mut param_dt),
            arg_ptr(&mut grad_dt),
            arg_ptr(&mut first_dt),
            arg_ptr(&mut second_dt),
        ];
        // SAFETY: The four disjoint buffers belong to this pool and hold `numel` values of their
        // validated `dtypes`. Arguments match `fire_cuda_adamw_f32_step`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_adamw_f32_step",
                CUDA_NANOCHAT_ADAMW_F32_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )
        }
    }

    fn launch_adamw_f32_multi_batch(
        &self,
        batch: &mut FireAdamwBatch,
        count: usize,
        total_blocks: u32,
    ) -> FireResult<PtxCacheHit> {
        let mut count_i32 = i32::try_from(count).map_err(|_| {
            FireError::InvalidArgument(format!(
                "CudaContext::launch_adamw_f32_multi_step: batch count {count} overflows i32"
            ))
        })?;
        let mut args = [arg_ptr(batch), arg_ptr(&mut count_i32)];
        // SAFETY: All non-empty item buffers were validated for pool ownership, capacity, and
        // disjointness. `FireAdamwBatch` matches the C ABI struct in `CUDA_NANOCHAT_ADAMW_F32_MULTI_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_adamw_f32_multi_step",
                CUDA_NANOCHAT_ADAMW_F32_MULTI_SRC,
                &[],
                [total_blocks, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )
        }
    }

    /// Updates packed CUDA `F32`/`F16`/`BF16` parameter and moment buffers in batched kernel launches.
    pub(crate) fn launch_adamw_f32_multi_step(
        &self,
        items: &mut [CudaAdamwF32MultiItem<'_>],
    ) -> FireResult<usize> {
        const OP: &str = "CudaContext::launch_adamw_f32_multi_step";
        if items.is_empty() {
            return Ok(0);
        }

        let mut write_ptrs = Vec::with_capacity(items.len() * 3);
        let mut read_ptrs = Vec::with_capacity(items.len());
        let mut item_blocks = Vec::with_capacity(items.len());
        let mut item_dtypes = Vec::with_capacity(items.len());

        for item in items.iter() {
            let dt_codes = [
                cuda_nanochat_float_dtype_code(item.dtypes[0])? as u8,
                cuda_nanochat_float_dtype_code(item.dtypes[1])? as u8,
                cuda_nanochat_float_dtype_code(item.dtypes[2])? as u8,
                cuda_nanochat_float_dtype_code(item.dtypes[3])? as u8,
            ];
            for ((buf, dt), label) in [
                ((&*item.param, item.dtypes[0]), "param"),
                ((item.grad, item.dtypes[1]), "grad"),
                ((&*item.first, item.dtypes[2]), "first"),
                ((&*item.second, item.dtypes[3]), "second"),
            ] {
                self.ensure_pool_nc(buf, OP, label)?;
                let required = checked_elem_bytes(item.numel, dt.byte_size(), OP, label)?;
                ensure_buf_capacity(buf, required, OP, label)?;
            }
            if item.coefficients.iter().any(|x| !x.is_finite())
                || item.coefficients[3] <= 0.0
                || item.coefficients[4] < 0.0
            {
                return Err(FireError::InvalidArgument(format!(
                    "{OP}: coefficients must be finite, with positive bias correction and nonnegative epsilon"
                )));
            }
            item_dtypes.push(dt_codes);
            if item.numel == 0 {
                item_blocks.push(0u64);
                continue;
            }
            let blocks = checked_u64(
                item.numel.div_ceil(ADAMW_MULTI_ELEMS_PER_BLOCK),
                OP,
                "blocks",
            )?;
            if blocks > ADAMW_MULTI_MAX_BLOCKS {
                return Err(FireError::InvalidArgument(format!(
                    "{OP}: item numel {} requires {blocks} blocks exceeding limit {ADAMW_MULTI_MAX_BLOCKS}",
                    item.numel
                )));
            }
            item_blocks.push(blocks);
            write_ptrs.push(item.param.device_ptr());
            write_ptrs.push(item.first.device_ptr());
            write_ptrs.push(item.second.device_ptr());
            read_ptrs.push(item.grad.device_ptr());
        }

        write_ptrs.sort_unstable();
        if write_ptrs.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: write target buffers must be distinct"
            )));
        }
        if read_ptrs
            .iter()
            .any(|ptr| write_ptrs.binary_search(ptr).is_ok())
        {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: gradient buffers must not alias write target buffers"
            )));
        }

        let mut batch = FireAdamwBatch::default();
        let mut count = 0usize;
        let mut total_blocks = 0u64;
        let mut launches = 0usize;

        for ((item, blocks), dt_codes) in items.iter().zip(item_blocks).zip(item_dtypes) {
            if item.numel == 0 {
                continue;
            }
            if count == ADAMW_MULTI_MAX_BATCH
                || (count > 0 && total_blocks.saturating_add(blocks) > ADAMW_MULTI_MAX_BLOCKS)
            {
                self.launch_adamw_f32_multi_batch(&mut batch, count, total_blocks as u32)?;
                launches += 1;
                batch = FireAdamwBatch::default();
                count = 0;
                total_blocks = 0;
            }
            batch.param[count] = item.param.device_ptr();
            batch.grad[count] = item.grad.device_ptr();
            batch.first[count] = item.first.device_ptr();
            batch.second[count] = item.second.device_ptr();
            batch.n[count] = checked_u64(item.numel, OP, "numel")?;
            batch.coeffs[count] = item.coefficients;
            batch.first_block[count] = total_blocks as u32;
            batch.dtypes[count] = dt_codes;
            count += 1;
            total_blocks += blocks;
        }
        if count > 0 {
            self.launch_adamw_f32_multi_batch(&mut batch, count, total_blocks as u32)?;
            launches += 1;
        }
        Ok(launches)
    }

    /// Launches `fire_cuda_lerp_tensor` for up-to-8D 3-way broadcast `lerp(start, end, weight)`
    /// across `F32`/`F16`/`BF16`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_lerp_tensor(
        &self,
        start: &CudaBuffer,
        end: &CudaBuffer,
        weight: &CudaBuffer,
        out: &mut CudaBuffer,
        start_offset: usize,
        end_offset: usize,
        weight_offset: usize,
        out_shape: &[usize],
        start_strides: &[isize],
        end_strides: &[isize],
        weight_strides: &[isize],
        dtype: DType,
    ) -> FireResult<PtxCacheHit> {
        const OP: &str = "CudaContext::launch_lerp_tensor";
        self.ensure_pool_nc(start, OP, "start")?;
        self.ensure_pool_nc(end, OP, "end")?;
        self.ensure_pool_nc(weight, OP, "weight")?;
        self.ensure_pool_nc(out, OP, "out")?;
        let mut dtype_code = cuda_nanochat_float_dtype_code(dtype)?;
        let mut meta =
            pack_broadcast3_meta(out_shape, start_strides, end_strides, weight_strides, OP)?;
        let elem_bytes = dtype.byte_size();
        let numel = checked_shape_numel(out_shape, OP)?;

        validate_signed_strided_bounds(
            start,
            start_offset,
            out_shape,
            start_strides,
            elem_bytes,
            OP,
            "start",
        )?;
        validate_signed_strided_bounds(
            end,
            end_offset,
            out_shape,
            end_strides,
            elem_bytes,
            OP,
            "end",
        )?;
        validate_signed_strided_bounds(
            weight,
            weight_offset,
            out_shape,
            weight_strides,
            elem_bytes,
            OP,
            "weight",
        )?;
        ensure_buf_capacity(
            out,
            checked_elem_bytes(numel, elem_bytes, OP, "out")?,
            OP,
            "out",
        )?;

        if numel == 0 {
            return Ok(PtxCacheHit::Memory);
        }

        let grid = grid_1d_strided(numel, OP)?;
        let mut s_ptr = start.device_ptr();
        let mut e_ptr = end.device_ptr();
        let mut w_ptr = weight.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut s_off = checked_u64(start_offset, OP, "start_offset")?;
        let mut e_off = checked_u64(end_offset, OP, "end_offset")?;
        let mut w_off = checked_u64(weight_offset, OP, "weight_offset")?;
        let mut n_u64 = checked_u64(numel, OP, "n")?;

        let mut args = [
            arg_ptr(&mut s_ptr),
            arg_ptr(&mut e_ptr),
            arg_ptr(&mut w_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut s_off),
            arg_ptr(&mut e_off),
            arg_ptr(&mut w_off),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut meta),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: All buffers belong to `self.pool` with validated capacities; `args` matches
        // `fire_cuda_lerp_tensor` in `CUDA_NANOCHAT_LERP_TENSOR_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_lerp_tensor",
                CUDA_NANOCHAT_LERP_TENSOR_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )
        }
    }

    /// Runs 3-way broadcast `lerp(start, end, weight)` natively on CUDA (`F32`/`F16`/`BF16`,
    /// rank <= 8).
    pub fn run_lerp_tensor(
        &self,
        start: TensorView<'_>,
        end: TensorView<'_>,
        weight: TensorView<'_>,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_lerp_tensor";
        if start.dtype != end.dtype || start.dtype != weight.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: dtype mismatch start={}, end={}, weight={}",
                start.dtype, end.dtype, weight.dtype
            )));
        }
        let s_buf = self.require_cuda_buf_nc(&start, OP, "start")?;
        let e_buf = self.require_cuda_buf_nc(&end, OP, "end")?;
        let w_buf = self.require_cuda_buf_nc(&weight, OP, "weight")?;
        let se_shape = Shape::broadcast(start.shape, end.shape)?;
        let out_shape = Shape::broadcast(&se_shape, weight.shape)?;
        let s_exp = start.strides.expand(start.shape, &out_shape)?;
        let e_exp = end.strides.expand(end.shape, &out_shape)?;
        let w_exp = weight.strides.expand(weight.shape, &out_shape)?;
        let s_st = usize_strides_to_isize(s_exp.as_slice(), OP, "start_strides")?;
        let e_st = usize_strides_to_isize(e_exp.as_slice(), OP, "end_strides")?;
        let w_st = usize_strides_to_isize(w_exp.as_slice(), OP, "weight_strides")?;
        let numel = out_shape.checked_numel()?;
        let out_bytes = checked_elem_bytes(numel, start.dtype.byte_size(), OP, "out")?;
        let mut out = self.pool.alloc_uninit(out_bytes)?;
        self.launch_lerp_tensor(
            s_buf,
            e_buf,
            w_buf,
            &mut out,
            start.offset,
            end.offset,
            weight.offset,
            out_shape.dims(),
            &s_st,
            &e_st,
            &w_st,
            start.dtype,
        )?;
        Ok(out)
    }

    // 3. Clamp Forward & Backward (`run_clamp`, `run_clamp_backward`)

    /// Executes elementwise `clamp(x, min, max)` natively on CUDA (`F32`/`F16`/`BF16`),
    /// materializing strided inputs via `run_contiguous_copy` and matching PyTorch NaN and
    /// `min > max` edge cases.
    pub fn run_clamp(
        &self,
        x: TensorView<'_>,
        min: Option<f64>,
        max: Option<f64>,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_clamp";
        let mut dtype_code = cuda_nanochat_float_dtype_code(x.dtype)?;
        if min.is_none() && max.is_none() {
            return Err(FireError::InvalidArgument(
                "clamp requires at least one of min or max".into(),
            ));
        }
        let numel = x.shape.checked_numel()?;
        let out_bytes = checked_elem_bytes(numel, x.dtype.byte_size(), OP, "out")?;
        let (x_ref, x_off_sz) = self.ensure_contiguous_cuda_nc(x, OP, "x")?;
        let out = self.pool.alloc_uninit(out_bytes)?;
        if numel == 0 {
            return Ok(out);
        }

        let grid = grid_1d_strided(numel, OP)?;
        let mut x_ptr = x_ref.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut x_off = checked_u64(x_off_sz, OP, "x_off")?;
        let mut n_u64 = checked_u64(numel, OP, "n")?;
        let mut has_min = u32::from(min.is_some());
        let mut min_val = min.map_or(0.0f32, |v| v as f32);
        let mut has_max = u32::from(max.is_some());
        let mut max_val = max.map_or(0.0f32, |v| v as f32);

        let mut args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut has_min),
            arg_ptr(&mut min_val),
            arg_ptr(&mut has_max),
            arg_ptr(&mut max_val),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: All buffers belong to `self.pool` with validated capacities; `args` matches
        // `fire_cuda_clamp` in `CUDA_NANOCHAT_CLAMP_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_clamp",
                CUDA_NANOCHAT_CLAMP_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        Ok(out)
    }

    /// Executes elementwise `clamp` backward natively on CUDA (`F32`/`F16`/`BF16`), quantizing
    /// bounds to `x.dtype` and matching PyTorch `NaN` and `min >= max` zero-gradient semantics.
    pub fn run_clamp_backward(
        &self,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
        min: Option<f64>,
        max: Option<f64>,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_clamp_backward";
        let mut dtype_code = cuda_nanochat_float_dtype_code(x.dtype)?;
        if grad_out.dtype != x.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "clamp_backward dtype mismatch: grad_out={} vs x={}",
                grad_out.dtype, x.dtype
            )));
        }
        if grad_out.shape != x.shape {
            return Err(FireError::ShapeMismatch(format!(
                "clamp_backward shape mismatch: grad_out={} vs x={}",
                grad_out.shape, x.shape
            )));
        }
        if min.is_none() && max.is_none() {
            return Err(FireError::InvalidArgument(
                "clamp_backward requires at least one of min or max".into(),
            ));
        }

        let numel = x.shape.checked_numel()?;
        let out_bytes = checked_elem_bytes(numel, x.dtype.byte_size(), OP, "out")?;
        let _ = self.require_cuda_buf_nc(&grad_out, OP, "grad_out")?;
        let _ = self.require_cuda_buf_nc(&x, OP, "x")?;
        if numel == 0 {
            return self.pool.alloc_zeroed(0);
        }

        let min_q = min.map(|v| quantize_bound_f64(v, x.dtype) as f32);
        let max_q = max.map(|v| quantize_bound_f64(v, x.dtype) as f32);
        if min_q.is_some_and(f32::is_nan)
            || max_q.is_some_and(f32::is_nan)
            || matches!((min_q, max_q), (Some(lo), Some(hi)) if lo >= hi)
        {
            return self.pool.alloc_zeroed(out_bytes);
        }

        let (go_ref, go_off_sz) = self.ensure_contiguous_cuda_nc(grad_out, OP, "grad_out")?;
        let (x_ref, x_off_sz) = self.ensure_contiguous_cuda_nc(x, OP, "x")?;
        let out = self.pool.alloc_uninit(out_bytes)?;

        let grid = grid_1d_strided(numel, OP)?;
        let mut go_ptr = go_ref.device_ptr();
        let mut x_ptr = x_ref.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut go_off = checked_u64(go_off_sz, OP, "go_off")?;
        let mut x_off = checked_u64(x_off_sz, OP, "x_off")?;
        let mut n_u64 = checked_u64(numel, OP, "n")?;
        let mut has_min = u32::from(min_q.is_some());
        let mut min_val = min_q.unwrap_or(0.0f32);
        let mut has_max = u32::from(max_q.is_some());
        let mut max_val = max_q.unwrap_or(0.0f32);

        let mut args = [
            arg_ptr(&mut go_ptr),
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut go_off),
            arg_ptr(&mut x_off),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut has_min),
            arg_ptr(&mut min_val),
            arg_ptr(&mut has_max),
            arg_ptr(&mut max_val),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: All buffers belong to `self.pool` with validated capacities; `args` matches
        // `fire_cuda_clamp_bwd` in `CUDA_NANOCHAT_CLAMP_BWD_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_clamp_bwd",
                CUDA_NANOCHAT_CLAMP_BWD_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        Ok(out)
    }

    // 9. Strided In-Place Mutators (`fill`, `copy_into`, `axpy`)

    /// Launches `fire_cuda_fill_strided`, writing `elem_bytes` (`1, 2, 4, 8, 16`) from `pattern`
    /// into an up-to-8D strided `dst` view on CUDA (supports all 17 Fire dtypes).
    pub fn launch_fill_strided(
        &self,
        dst: &mut CudaBuffer,
        shape: &Shape,
        strides: &Strides,
        offset: usize,
        elem_bytes: usize,
        pattern: [u8; 16],
    ) -> FireResult<PtxCacheHit> {
        const OP: &str = "CudaContext::launch_fill_strided";
        self.ensure_pool_nc(dst, OP, "dst")?;
        if !matches!(elem_bytes, 1 | 2 | 4 | 8 | 16) {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: elem_bytes must be one of 1, 2, 4, 8, 16; got {elem_bytes}"
            )));
        }
        let st_i = usize_strides_to_isize(strides.as_slice(), OP, "dst_strides")?;
        let mut meta = pack_strided1_meta(shape.dims(), &st_i, OP)?;
        validate_signed_strided_bounds(dst, offset, shape.dims(), &st_i, elem_bytes, OP, "dst")?;
        let numel = shape.checked_numel()?;
        if numel == 0 {
            return Ok(PtxCacheHit::Memory);
        }

        let grid = grid_1d_strided(numel, OP)?;
        let mut dst_ptr = dst.device_ptr();
        let mut dst_off = checked_u64(offset, OP, "dst_offset")?;
        let mut n_u64 = checked_u64(numel, OP, "n")?;
        let mut eb_u32 = checked_u32(elem_bytes, OP, "elem_bytes")?;
        let mut pat_lo = u64::from_le_bytes([
            pattern[0], pattern[1], pattern[2], pattern[3], pattern[4], pattern[5], pattern[6],
            pattern[7],
        ]);
        let mut pat_hi = u64::from_le_bytes([
            pattern[8],
            pattern[9],
            pattern[10],
            pattern[11],
            pattern[12],
            pattern[13],
            pattern[14],
            pattern[15],
        ]);

        let mut args = [
            arg_ptr(&mut dst_ptr),
            arg_ptr(&mut dst_off),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut meta),
            arg_ptr(&mut eb_u32),
            arg_ptr(&mut pat_lo),
            arg_ptr(&mut pat_hi),
        ];
        // SAFETY: `dst` belongs to `self.pool` with validated strided capacity; `args` matches
        // `fire_cuda_fill_strided` in `CUDA_NANOCHAT_FILL_STRIDED_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_fill_strided",
                CUDA_NANOCHAT_FILL_STRIDED_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )
        }
    }

    /// Encodes `val` for any of the 17 Fire [`DType`]s and fills a strided CUDA view in-place.
    pub fn run_fill_strided(
        &self,
        dst: &mut CudaBuffer,
        shape: &Shape,
        strides: &Strides,
        offset: usize,
        dtype: DType,
        val: f64,
    ) -> FireResult<PtxCacheHit> {
        let pattern = encode_fill_pattern_16(dtype, val);
        self.launch_fill_strided(dst, shape, strides, offset, dtype.byte_size(), pattern)
    }

    /// Launches `fire_cuda_copy_into_strided`, copying dense contiguous `src` (`elem_bytes` in
    /// `1, 2, 4, 8, 16`) into an up-to-8D strided `dst` view on CUDA (supports all 17 dtypes,
    /// safely handling buffer aliasing).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_copy_into_strided(
        &self,
        dst: &mut CudaBuffer,
        dst_shape: &Shape,
        dst_strides: &Strides,
        dst_offset: usize,
        elem_bytes: usize,
        src: &CudaBuffer,
        src_offset: usize,
    ) -> FireResult<PtxCacheHit> {
        const OP: &str = "CudaContext::launch_copy_into_strided";
        self.ensure_pool_nc(dst, OP, "dst")?;
        self.ensure_pool_nc(src, OP, "src")?;
        if !matches!(elem_bytes, 1 | 2 | 4 | 8 | 16) {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: elem_bytes must be one of 1, 2, 4, 8, 16; got {elem_bytes}"
            )));
        }
        let st_i = usize_strides_to_isize(dst_strides.as_slice(), OP, "dst_strides")?;
        let mut meta = pack_strided1_meta(dst_shape.dims(), &st_i, OP)?;
        let numel = dst_shape.checked_numel()?;
        validate_signed_strided_bounds(
            dst,
            dst_offset,
            dst_shape.dims(),
            &st_i,
            elem_bytes,
            OP,
            "dst",
        )?;
        ensure_buf_capacity(
            src,
            checked_range_bytes(src_offset, numel, elem_bytes, OP, "src")?,
            OP,
            "src",
        )?;
        if numel == 0 {
            return Ok(PtxCacheHit::Memory);
        }

        // Guard against aliasing when `dst` and `src` point to the same VRAM allocation.
        let (src_ref, effective_src_off) = if dst.device_ptr() == src.device_ptr() {
            let bytes = checked_elem_bytes(numel, elem_bytes, OP, "src_alias_tmp")?;
            let mut tmp = self.pool.alloc_uninit(bytes)?;
            let flat_sh = Shape::new(&[numel]);
            let flat_st = Strides::contiguous(&flat_sh);
            self.launch_copy_into_strided(
                &mut tmp, &flat_sh, &flat_st, 0, elem_bytes, src, src_offset,
            )?;
            (CudaBufRef::Owned(tmp), 0usize)
        } else {
            (CudaBufRef::Borrowed(src), src_offset)
        };

        let grid = grid_1d_strided(numel, OP)?;
        let mut src_ptr = src_ref.device_ptr();
        let mut dst_ptr = dst.device_ptr();
        let mut src_off = checked_u64(effective_src_off, OP, "src_offset")?;
        let mut dst_off = checked_u64(dst_offset, OP, "dst_offset")?;
        let mut n_u64 = checked_u64(numel, OP, "n")?;
        let mut eb_u32 = checked_u32(elem_bytes, OP, "elem_bytes")?;

        let mut args = [
            arg_ptr(&mut src_ptr),
            arg_ptr(&mut dst_ptr),
            arg_ptr(&mut src_off),
            arg_ptr(&mut dst_off),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut meta),
            arg_ptr(&mut eb_u32),
        ];
        // SAFETY: `src_ref` and `dst` are non-aliasing buffers in `self.pool` with validated
        // capacities; `args` matches `fire_cuda_copy_into_strided`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_copy_into_strided",
                CUDA_NANOCHAT_COPY_INTO_STRIDED_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )
        }
    }

    /// Launches `fire_cuda_axpy_strided`, computing in-place `dst_view += alpha * rhs_view` in
    /// `f32` accumulation across `F32`/`F16`/`BF16` up to rank 8 (with broadcast `rhs` and
    /// aliasing protection).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_axpy_strided(
        &self,
        dst: &mut CudaBuffer,
        shape: &Shape,
        dst_strides: &Strides,
        dst_offset: usize,
        dtype: DType,
        rhs: TensorView<'_>,
        alpha: f32,
    ) -> FireResult<PtxCacheHit> {
        const OP: &str = "CudaContext::launch_axpy_strided";
        self.ensure_pool_nc(dst, OP, "dst")?;
        let mut dtype_code = cuda_nanochat_float_dtype_code(dtype)?;
        if rhs.dtype != dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: dtype mismatch dst={dtype} vs rhs={}",
                rhs.dtype
            )));
        }
        let rhs_buf = self.require_cuda_buf_nc(&rhs, OP, "rhs")?;
        let rhs_exp = rhs.strides.expand(rhs.shape, shape)?;
        let dst_st_i = usize_strides_to_isize(dst_strides.as_slice(), OP, "dst_strides")?;
        let rhs_st_i = usize_strides_to_isize(rhs_exp.as_slice(), OP, "rhs_strides")?;
        let elem_bytes = dtype.byte_size();
        validate_signed_strided_bounds(
            dst,
            dst_offset,
            shape.dims(),
            &dst_st_i,
            elem_bytes,
            OP,
            "dst",
        )?;
        validate_signed_strided_bounds(
            rhs_buf,
            rhs.offset,
            shape.dims(),
            &rhs_st_i,
            elem_bytes,
            OP,
            "rhs",
        )?;

        let numel = shape.checked_numel()?;
        if numel == 0 {
            return Ok(PtxCacheHit::Memory);
        }

        let (rhs_ref, rhs_off_sz, rhs_st_final) = if dst.device_ptr() == rhs_buf.device_ptr() {
            let expanded_view = TensorView {
                buf: rhs.buf,
                shape,
                strides: &rhs_exp,
                offset: rhs.offset,
                dtype,
            };
            let owned = self.run_contiguous_copy(expanded_view)?;
            let contig = Strides::contiguous(shape);
            let contig_i = usize_strides_to_isize(contig.as_slice(), OP, "rhs_contig_strides")?;
            (CudaBufRef::Owned(owned), 0usize, contig_i)
        } else {
            (CudaBufRef::Borrowed(rhs_buf), rhs.offset, rhs_st_i)
        };

        let mut meta = if *dst_strides == Strides::contiguous(shape) && dst_st_i == rhs_st_final {
            pack_broadcast2_meta(&[numel], &[1], &[1], OP)?
        } else {
            pack_broadcast2_meta(shape.dims(), &dst_st_i, &rhs_st_final, OP)?
        };
        let grid = grid_1d_strided(numel, OP)?;
        let mut dst_ptr = dst.device_ptr();
        let mut rhs_ptr = rhs_ref.device_ptr();
        let mut dst_off = checked_u64(dst_offset, OP, "dst_offset")?;
        let mut rhs_off = checked_u64(rhs_off_sz, OP, "rhs_offset")?;
        let mut n_u64 = checked_u64(numel, OP, "n")?;
        let mut alpha_f32 = alpha;

        let mut args = [
            arg_ptr(&mut dst_ptr),
            arg_ptr(&mut rhs_ptr),
            arg_ptr(&mut dst_off),
            arg_ptr(&mut rhs_off),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut meta),
            arg_ptr(&mut alpha_f32),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: `dst` and `rhs_ref` are non-aliasing buffers in `self.pool` with validated
        // capacities; `args` matches `fire_cuda_axpy_strided`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_axpy_strided",
                CUDA_NANOCHAT_AXPY_STRIDED_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )
        }
    }
}
