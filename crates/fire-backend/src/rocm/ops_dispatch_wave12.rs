//! Wave 12 ROCm runtime dispatch helpers for the 18 extended HIPRTC kernels.
//!
//! Exposes 21 `RocmContext::run_wave12_*` public launchers symmetric with `CudaContext`,
//! validating ROCm pool ownership, dtype compatibility, and buffer bounds before dispatching
//! standalone HIPRTC kernels via `RocmContext::launch_cached_kernel`.

use std::ffi::c_void;
use std::ptr;

use fire_types::{DType, FireError, FireResult, Shape, Strides};

use crate::cpu::grid_pool_adv::{
    validate_affine_grid, validate_grid_sample, validate_grid_sample_backward,
};
use crate::cpu::spatial_ext::{
    validate_conv3d, validate_conv_transpose2d, validate_csr_spmm, Conv3dParams,
    ConvTranspose2dParams,
};
use crate::cpu::{read_float_at, write_float_at};
use crate::dispatch_adv_vision::{GridSampleMode, GridSamplePaddingMode};
use crate::rocm::driver::HipDevicePtr;
use crate::rocm::kernels::rocm_float_dtype_code;
use crate::rocm::kernels_wave12::{
    HIP_WAVE12_AMAX_AMIN_BWD_SRC, HIP_WAVE12_AMAX_AMIN_FWD_SRC, HIP_WAVE12_BINARY_FUSED_SRC,
    HIP_WAVE12_CONV3D_FWD_SRC, HIP_WAVE12_CONV_TRANSPOSE2D_FWD_SRC, HIP_WAVE12_FFT_SPMM_SRC,
    HIP_WAVE12_GRID_SAMPLE_SRC, HIP_WAVE12_LOGSUMEXP_BWD_SRC, HIP_WAVE12_LOGSUMEXP_FWD_SRC,
    HIP_WAVE12_NAN_REDUCE_SRC, HIP_WAVE12_ORDER_STATS_SRC, HIP_WAVE12_PROD_BWD_SRC,
    HIP_WAVE12_PROD_FWD_SRC, HIP_WAVE12_SCATTER_REDUCE_BWD_SRC, HIP_WAVE12_SCATTER_REDUCE_FWD_SRC,
    HIP_WAVE12_SEGMENT_REDUCE_BWD_SRC, HIP_WAVE12_SEGMENT_REDUCE_FWD_SRC,
    HIP_WAVE12_UNARY_PRED_SRC,
};
use crate::rocm::pool::RocmBuffer;
use crate::rocm::RocmContext;
use crate::{StorageBuffer, TensorView};

const BLOCK_1D: u32 = 256;
const MOCK_ROCM_DEVICE_NAME: &str = "Mock ROCm GPU";

// ============================================================================
// Private Validation, Layout, and Scalar Dtype Helpers
// ============================================================================

#[inline]
fn is_mock_rocm(ctx: &RocmContext) -> bool {
    ctx.device_name() == MOCK_ROCM_DEVICE_NAME
}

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

#[inline]
fn index_is_i64(dtype: DType, op: &str, name: &str) -> FireResult<i32> {
    match dtype {
        DType::I32 => Ok(0),
        DType::I64 => Ok(1),
        other => Err(FireError::DTypeMismatch(format!(
            "{op}: '{name}' must have dtype I32 or I64, got {other}"
        ))),
    }
}

#[inline]
fn checked_grid_1d(n: usize, op: &str) -> FireResult<u32> {
    let blocks = n.div_ceil(BLOCK_1D as usize);
    u32::try_from(blocks).map_err(|_| {
        FireError::InvalidArgument(format!(
            "{op}: 1D grid size ({blocks} blocks for {n} items) overflows u32"
        ))
    })
}

#[inline]
fn checked_u64(v: usize, op: &str, label: &str) -> FireResult<u64> {
    u64::try_from(v)
        .map_err(|_| FireError::InvalidArgument(format!("{op}: {label} ({v}) overflows u64")))
}

#[inline]
fn checked_u32(v: usize, op: &str, label: &str) -> FireResult<u32> {
    u32::try_from(v)
        .map_err(|_| FireError::InvalidArgument(format!("{op}: {label} ({v}) overflows u32")))
}

#[inline]
fn checked_bytes(elems: usize, elem_bytes: usize, op: &str) -> FireResult<usize> {
    elems
        .checked_mul(elem_bytes)
        .ok_or_else(|| FireError::InvalidArgument(format!("{op}: byte size overflows usize")))
}

enum RocmBufRef<'a> {
    Borrowed(&'a RocmBuffer),
    Owned(RocmBuffer),
}

impl RocmBufRef<'_> {
    #[inline]
    fn as_buf(&self) -> &RocmBuffer {
        match self {
            Self::Borrowed(b) => b,
            Self::Owned(b) => b,
        }
    }

    #[inline]
    fn device_ptr(&self) -> HipDevicePtr {
        self.as_buf().device_ptr()
    }
}

#[inline]
fn require_rocm_view<'a>(
    ctx: &RocmContext,
    view: &TensorView<'a>,
    op: &str,
    name: &str,
    require_contiguous: bool,
) -> FireResult<&'a RocmBuffer> {
    let buf = match view.buf {
        StorageBuffer::Rocm(b) => b,
        other => {
            return Err(FireError::DeviceMismatch(format!(
                "{op}: '{name}' must reside on Device::Rocm, got {}",
                other.device()
            )));
        }
    };
    if !buf.belongs_to_pool(&ctx.pool) {
        return Err(FireError::DeviceMismatch(format!(
            "{op}: '{name}' (rocm:{}) does not belong to context rocm:{}",
            buf.ordinal(),
            ctx.ordinal()
        )));
    }
    if view.shape.dims().len() != view.strides.as_slice().len() {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: '{name}' shape rank {} does not match strides len {}",
            view.shape.dims().len(),
            view.strides.as_slice().len()
        )));
    }
    if require_contiguous && !view.is_contiguous() {
        return Err(FireError::InvalidArgument(format!(
            "{op}: '{name}' must be contiguous on ROCm"
        )));
    }
    let numel = view.shape.checked_numel()?;
    if numel > 0 {
        let elem_bytes = view.dtype.byte_size();
        let max_elem = if view.is_contiguous() {
            view.offset
                .checked_add(numel - 1)
                .ok_or_else(|| FireError::OutOfBounds(format!("{op}: '{name}' offset overflow")))?
        } else {
            let mut max_off = view.offset;
            for (&d, &s) in view.shape.dims().iter().zip(view.strides.as_slice()) {
                let term = (d - 1).checked_mul(s).ok_or_else(|| {
                    FireError::OutOfBounds(format!("{op}: '{name}' stride span overflow"))
                })?;
                max_off = max_off.checked_add(term).ok_or_else(|| {
                    FireError::OutOfBounds(format!("{op}: '{name}' max offset overflow"))
                })?;
            }
            max_off
        };
        let need_elems = max_elem
            .checked_add(1)
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: '{name}' end overflow")))?;
        let need_bytes = checked_bytes(need_elems, elem_bytes, op)?;
        if buf.len() < need_bytes {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: buffer '{name}' too small: got {} bytes, need at least {need_bytes} bytes",
                buf.len()
            )));
        }
        if elem_bytes > 0 && buf.device_ptr().is_null() {
            return Err(FireError::InvalidArgument(format!(
                "{op}: buffer '{name}' has null device pointer for {need_bytes}-byte access"
            )));
        }
    }
    Ok(buf)
}

fn ensure_contiguous_rocm<'a>(
    ctx: &RocmContext,
    view: &TensorView<'a>,
    op: &str,
    name: &str,
) -> FireResult<(RocmBufRef<'a>, usize)> {
    let buf = require_rocm_view(ctx, view, op, name, false)?;
    let numel = view.shape.checked_numel()?;
    if view.is_contiguous() {
        return Ok((RocmBufRef::Borrowed(buf), view.offset));
    }
    if numel == 0 {
        return Ok((RocmBufRef::Owned(ctx.alloc_zeroed(0)?), 0));
    }
    let elem_bytes = view.dtype.byte_size();
    let src_bytes = buf.read_to_host_bytes()?;
    let out_bytes = checked_bytes(numel, elem_bytes, op)?;
    let mut dense = vec![0u8; out_bytes];
    for flat in 0..numel {
        let elem_off = view.strides.offset_for_flat(view.shape, view.offset, flat);
        let src_start = elem_off.checked_mul(elem_bytes).ok_or_else(|| {
            FireError::OutOfBounds(format!("{op}: '{name}' element offset overflow"))
        })?;
        let src_end = src_start.checked_add(elem_bytes).ok_or_else(|| {
            FireError::OutOfBounds(format!("{op}: '{name}' element end overflow"))
        })?;
        let src_slice = src_bytes.get(src_start..src_end).ok_or_else(|| {
            FireError::OutOfBounds(format!(
                "{op}: '{name}' element {elem_off} out of bounds for {} bytes",
                src_bytes.len()
            ))
        })?;
        let dst_start = flat * elem_bytes;
        dense[dst_start..dst_start + elem_bytes].copy_from_slice(src_slice);
    }
    let owned = ctx.alloc_from_bytes(&dense)?;
    Ok((RocmBufRef::Owned(owned), 0))
}

#[inline]
fn validate_dim_and_layout(
    shape: &Shape,
    dim: usize,
    op: &str,
) -> FireResult<(usize, usize, usize)> {
    let rank = shape.rank();
    if rank == 0 {
        if dim != 0 {
            return Err(FireError::InvalidArgument(format!(
                "{op}: dimension {dim} out of range for 0-D scalar"
            )));
        }
        return Ok((1, 1, 1));
    }
    if dim >= rank {
        return Err(FireError::InvalidArgument(format!(
            "{op}: dimension {dim} out of range for shape {shape}"
        )));
    }
    let dims = shape.dims();
    let outer = dims[..dim].iter().try_fold(1usize, |acc, &d| {
        acc.checked_mul(d)
            .ok_or_else(|| FireError::InvalidArgument(format!("{op}: outer dims overflow usize")))
    })?;
    let axis = dims[dim];
    let inner = dims[dim + 1..].iter().try_fold(1usize, |acc, &d| {
        acc.checked_mul(d)
            .ok_or_else(|| FireError::InvalidArgument(format!("{op}: inner dims overflow usize")))
    })?;
    Ok((outer, axis, inner))
}

fn pack_u64_slice_bytes(vals: &[u64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn read_device_err_flag(flag_buf: &RocmBuffer) -> FireResult<u32> {
    let bytes = flag_buf.read_to_host_bytes()?;
    if bytes.len() >= 4 {
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    } else {
        Ok(0)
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

fn check_csr_spmm_err_flag(
    flag_buf: &RocmBuffer,
    op: &str,
    k: usize,
    nnz: usize,
) -> FireResult<()> {
    let code = read_device_err_flag(flag_buf)?;
    if (code & 1u32) != 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op}: invalid CSR crow_indices range (must satisfy monotonic 0 == crow[0] <= ... <= crow[m] == nnz={nnz}, device error flag {code})"
        )));
    }
    if (code & 2u32) != 0 {
        return Err(FireError::OutOfBounds(format!(
            "{op}: CSR col_indices out of bounds for k={k} (device error flag {code})"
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

fn decode_grid_sample_modes(
    mode: u32,
    padding_mode: u32,
    op: &str,
) -> FireResult<(GridSampleMode, GridSamplePaddingMode)> {
    let gs_mode = match mode {
        0 => GridSampleMode::Bilinear,
        1 => GridSampleMode::Nearest,
        2 => GridSampleMode::Bicubic,
        _ => {
            return Err(FireError::InvalidArgument(format!(
                "{op}: invalid grid_sample mode {mode} (expected 0=bilinear, 1=nearest, 2=bicubic)"
            )));
        }
    };
    let gs_pad = match padding_mode {
        0 => GridSamplePaddingMode::Zeros,
        1 => GridSamplePaddingMode::Border,
        2 => GridSamplePaddingMode::Reflection,
        _ => {
            return Err(FireError::InvalidArgument(format!(
                "{op}: invalid grid_sample padding_mode {padding_mode} (expected 0=zeros, 1=border, 2=reflection)"
            )));
        }
    };
    Ok((gs_mode, gs_pad))
}

// ============================================================================
// 21 Wave 12 Public Launchers on `RocmContext`
// ============================================================================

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

    /// 15. Launches grouped dilated 3D convolution `fire_hip_wave12_conv3d_fwd`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_wave12_conv3d_fwd(
        &self,
        input: TensorView<'_>,
        weight: TensorView<'_>,
        bias: Option<TensorView<'_>>,
        stride: [usize; 3],
        padding: [usize; 3],
        dilation: [usize; 3],
        groups: usize,
    ) -> FireResult<RocmBuffer> {
        const OP: &str = "RocmContext::run_wave12_conv3d_fwd";
        let params = Conv3dParams {
            stride,
            padding,
            dilation,
            groups,
        };
        let out_shape = validate_conv3d(&input, &weight, bias.as_ref(), params)?;
        let mut dtype_code = rocm_float_dtype_code(input.dtype)?;
        let (x_buf, x_off_sz) = ensure_contiguous_rocm(self, &input, OP, "input")?;
        let (w_buf, w_off_sz) = ensure_contiguous_rocm(self, &weight, OP, "weight")?;
        let b_pair = match bias.as_ref() {
            Some(bv) => Some(ensure_contiguous_rocm(self, bv, OP, "bias")?),
            None => None,
        };
        let (mut b_ptr, mut b_off, mut has_bias): (HipDevicePtr, u64, i32) =
            if let Some((ref bb, bo)) = b_pair {
                (bb.device_ptr(), checked_u64(bo, OP, "b_offset")?, 1)
            } else {
                (ptr::null_mut(), 0, 0)
            };

        let out_numel = out_shape.checked_numel()?;
        let out = self.alloc_zeroed(checked_bytes(out_numel, input.dtype.byte_size(), OP)?)?;
        if out_numel == 0 {
            return Ok(out);
        }

        let x_d = input.shape.dims();
        let w_d = weight.shape.dims();
        let o_d = out_shape.dims();
        let mut x_ptr = x_buf.device_ptr();
        let mut w_ptr = w_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut x_off = checked_u64(x_off_sz, OP, "x_offset")?;
        let mut w_off = checked_u64(w_off_sz, OP, "w_offset")?;
        let mut batch = checked_u32(x_d[0], OP, "batch")?;
        let mut c_in = checked_u32(x_d[1], OP, "c_in")?;
        let mut d_in = checked_u32(x_d[2], OP, "d_in")?;
        let mut h_in = checked_u32(x_d[3], OP, "h_in")?;
        let mut w_in = checked_u32(x_d[4], OP, "w_in")?;
        let mut c_out = checked_u32(o_d[1], OP, "c_out")?;
        let mut k_d = checked_u32(w_d[2], OP, "k_d")?;
        let mut k_h = checked_u32(w_d[3], OP, "k_h")?;
        let mut k_w = checked_u32(w_d[4], OP, "k_w")?;
        let mut d_out = checked_u32(o_d[2], OP, "d_out")?;
        let mut h_out = checked_u32(o_d[3], OP, "h_out")?;
        let mut w_out = checked_u32(o_d[4], OP, "w_out")?;
        let mut sd = checked_u32(stride[0], OP, "stride_d")?;
        let mut sh = checked_u32(stride[1], OP, "stride_h")?;
        let mut sw = checked_u32(stride[2], OP, "stride_w")?;
        let mut pd = checked_u32(padding[0], OP, "pad_d")?;
        let mut ph = checked_u32(padding[1], OP, "pad_h")?;
        let mut pw = checked_u32(padding[2], OP, "pad_w")?;
        let mut dd = checked_u32(dilation[0], OP, "dil_d")?;
        let mut dh = checked_u32(dilation[1], OP, "dil_h")?;
        let mut dw = checked_u32(dilation[2], OP, "dil_w")?;
        let mut gr = checked_u32(groups, OP, "groups")?;
        let grid_x = checked_grid_1d(out_numel, OP)?;

        let mut args: [*mut c_void; 31] = [
            (&mut x_ptr as *mut HipDevicePtr).cast(),
            (&mut w_ptr as *mut HipDevicePtr).cast(),
            (&mut b_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut x_off as *mut u64).cast(),
            (&mut w_off as *mut u64).cast(),
            (&mut b_off as *mut u64).cast(),
            (&mut has_bias as *mut i32).cast(),
            (&mut batch as *mut u32).cast(),
            (&mut c_in as *mut u32).cast(),
            (&mut d_in as *mut u32).cast(),
            (&mut h_in as *mut u32).cast(),
            (&mut w_in as *mut u32).cast(),
            (&mut c_out as *mut u32).cast(),
            (&mut k_d as *mut u32).cast(),
            (&mut k_h as *mut u32).cast(),
            (&mut k_w as *mut u32).cast(),
            (&mut d_out as *mut u32).cast(),
            (&mut h_out as *mut u32).cast(),
            (&mut w_out as *mut u32).cast(),
            (&mut sd as *mut u32).cast(),
            (&mut sh as *mut u32).cast(),
            (&mut sw as *mut u32).cast(),
            (&mut pd as *mut u32).cast(),
            (&mut ph as *mut u32).cast(),
            (&mut pw as *mut u32).cast(),
            (&mut dd as *mut u32).cast(),
            (&mut dh as *mut u32).cast(),
            (&mut dw as *mut u32).cast(),
            (&mut gr as *mut u32).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_wave12_conv3d_fwd` in `HIP_WAVE12_CONV3D_FWD_SRC`;
        // all device buffers belong to `self.pool` and were bounds-verified above.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_wave12_conv3d_fwd",
                HIP_WAVE12_CONV3D_FWD_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_rocm(self) {
            let b_buf = b_pair.as_ref().map(|(bb, bo)| (bb.as_buf(), *bo));
            mock_sim::sim_conv3d_fwd(
                x_buf.as_buf(),
                w_buf.as_buf(),
                b_buf,
                &out,
                x_off_sz,
                w_off_sz,
                x_d,
                w_d,
                o_d,
                stride,
                padding,
                dilation,
                groups,
                input.dtype,
            )?;
        }
        Ok(out)
    }

    /// 16. Launches grouped dilated 2D transposed convolution `fire_hip_wave12_conv_transpose2d_fwd`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_wave12_conv_transpose2d_fwd(
        &self,
        input: TensorView<'_>,
        weight: TensorView<'_>,
        bias: Option<TensorView<'_>>,
        stride: [usize; 2],
        padding: [usize; 2],
        output_padding: [usize; 2],
        dilation: [usize; 2],
        groups: usize,
    ) -> FireResult<RocmBuffer> {
        const OP: &str = "RocmContext::run_wave12_conv_transpose2d_fwd";
        let params = ConvTranspose2dParams {
            stride,
            padding,
            output_padding,
            dilation,
            groups,
        };
        let out_shape = validate_conv_transpose2d(&input, &weight, bias.as_ref(), params)?;
        let mut dtype_code = rocm_float_dtype_code(input.dtype)?;
        let (x_buf, x_off_sz) = ensure_contiguous_rocm(self, &input, OP, "input")?;
        let (w_buf, w_off_sz) = ensure_contiguous_rocm(self, &weight, OP, "weight")?;
        let b_pair = match bias.as_ref() {
            Some(bv) => Some(ensure_contiguous_rocm(self, bv, OP, "bias")?),
            None => None,
        };
        let (mut b_ptr, mut b_off, mut has_bias): (HipDevicePtr, u64, i32) =
            if let Some((ref bb, bo)) = b_pair {
                (bb.device_ptr(), checked_u64(bo, OP, "b_offset")?, 1)
            } else {
                (ptr::null_mut(), 0, 0)
            };

        let out_numel = out_shape.checked_numel()?;
        let out = self.alloc_zeroed(checked_bytes(out_numel, input.dtype.byte_size(), OP)?)?;
        if out_numel == 0 {
            return Ok(out);
        }

        let x_d = input.shape.dims();
        let w_d = weight.shape.dims();
        let o_d = out_shape.dims();
        let mut x_ptr = x_buf.device_ptr();
        let mut w_ptr = w_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut x_off = checked_u64(x_off_sz, OP, "x_offset")?;
        let mut w_off = checked_u64(w_off_sz, OP, "w_offset")?;
        let mut batch = checked_u32(x_d[0], OP, "batch")?;
        let mut c_in = checked_u32(x_d[1], OP, "c_in")?;
        let mut h_in = checked_u32(x_d[2], OP, "h_in")?;
        let mut w_in = checked_u32(x_d[3], OP, "w_in")?;
        let mut c_out = checked_u32(o_d[1], OP, "c_out")?;
        let mut k_h = checked_u32(w_d[2], OP, "k_h")?;
        let mut k_w = checked_u32(w_d[3], OP, "k_w")?;
        let mut h_out = checked_u32(o_d[2], OP, "h_out")?;
        let mut w_out = checked_u32(o_d[3], OP, "w_out")?;
        let mut sh = checked_u32(stride[0], OP, "stride_h")?;
        let mut sw = checked_u32(stride[1], OP, "stride_w")?;
        let mut ph = checked_u32(padding[0], OP, "pad_h")?;
        let mut pw = checked_u32(padding[1], OP, "pad_w")?;
        let mut dh = checked_u32(dilation[0], OP, "dil_h")?;
        let mut dw = checked_u32(dilation[1], OP, "dil_w")?;
        let mut gr = checked_u32(groups, OP, "groups")?;
        let grid_x = checked_grid_1d(out_numel, OP)?;

        let mut args: [*mut c_void; 25] = [
            (&mut x_ptr as *mut HipDevicePtr).cast(),
            (&mut w_ptr as *mut HipDevicePtr).cast(),
            (&mut b_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut x_off as *mut u64).cast(),
            (&mut w_off as *mut u64).cast(),
            (&mut b_off as *mut u64).cast(),
            (&mut has_bias as *mut i32).cast(),
            (&mut batch as *mut u32).cast(),
            (&mut c_in as *mut u32).cast(),
            (&mut h_in as *mut u32).cast(),
            (&mut w_in as *mut u32).cast(),
            (&mut c_out as *mut u32).cast(),
            (&mut k_h as *mut u32).cast(),
            (&mut k_w as *mut u32).cast(),
            (&mut h_out as *mut u32).cast(),
            (&mut w_out as *mut u32).cast(),
            (&mut sh as *mut u32).cast(),
            (&mut sw as *mut u32).cast(),
            (&mut ph as *mut u32).cast(),
            (&mut pw as *mut u32).cast(),
            (&mut dh as *mut u32).cast(),
            (&mut dw as *mut u32).cast(),
            (&mut gr as *mut u32).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_wave12_conv_transpose2d_fwd` in
        // `HIP_WAVE12_CONV_TRANSPOSE2D_FWD_SRC`; buffers were bounds-verified above.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_wave12_conv_transpose2d_fwd",
                HIP_WAVE12_CONV_TRANSPOSE2D_FWD_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_rocm(self) {
            let b_buf = b_pair.as_ref().map(|(bb, bo)| (bb.as_buf(), *bo));
            mock_sim::sim_conv_transpose2d_fwd(
                x_buf.as_buf(),
                w_buf.as_buf(),
                b_buf,
                &out,
                x_off_sz,
                w_off_sz,
                x_d,
                w_d,
                o_d,
                stride,
                padding,
                dilation,
                groups,
                input.dtype,
            )?;
        }
        Ok(out)
    }

    /// 17. Launches 4D/5D `fire_hip_wave12_grid_sample_fwd`.
    pub fn run_wave12_grid_sample_fwd(
        &self,
        input: TensorView<'_>,
        grid: TensorView<'_>,
        mode: u32,
        padding_mode: u32,
        align_corners: bool,
    ) -> FireResult<RocmBuffer> {
        const OP: &str = "RocmContext::run_wave12_grid_sample_fwd";
        let (gs_mode, gs_pad) = decode_grid_sample_modes(mode, padding_mode, OP)?;
        let out_shape = validate_grid_sample(&input, &grid, gs_mode, gs_pad, align_corners)?;
        let mut dtype_code = rocm_float_dtype_code(input.dtype)?;
        let (inp_buf, inp_off_sz) = ensure_contiguous_rocm(self, &input, OP, "input")?;
        let (grid_buf, grid_off_sz) = ensure_contiguous_rocm(self, &grid, OP, "grid")?;

        let out_numel = out_shape.checked_numel()?;
        let out = self.alloc_zeroed(checked_bytes(out_numel, input.dtype.byte_size(), OP)?)?;
        if out_numel == 0 {
            return Ok(out);
        }

        let is_5d_bool = input.shape.rank() == 5;
        let in_d = input.shape.dims();
        let o_d = out_shape.dims();
        let (d_in_v, h_in_v, w_in_v, d_out_v, h_out_v, w_out_v) = if is_5d_bool {
            (in_d[2], in_d[3], in_d[4], o_d[2], o_d[3], o_d[4])
        } else {
            (1, in_d[2], in_d[3], 1, o_d[2], o_d[3])
        };

        let mut inp_ptr = inp_buf.device_ptr();
        let mut grid_ptr = grid_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut inp_off = checked_u64(inp_off_sz, OP, "inp_offset")?;
        let mut grid_off = checked_u64(grid_off_sz, OP, "grid_offset")?;
        let mut batch = checked_u32(in_d[0], OP, "batch")?;
        let mut channels = checked_u32(in_d[1], OP, "channels")?;
        let mut d_in = checked_u32(d_in_v, OP, "d_in")?;
        let mut h_in = checked_u32(h_in_v, OP, "h_in")?;
        let mut w_in = checked_u32(w_in_v, OP, "w_in")?;
        let mut d_out = checked_u32(d_out_v, OP, "d_out")?;
        let mut h_out = checked_u32(h_out_v, OP, "h_out")?;
        let mut w_out = checked_u32(w_out_v, OP, "w_out")?;
        let mut is_5d = u32::from(is_5d_bool);
        let mut mode_u32 = mode;
        let mut pad_u32 = padding_mode;
        let mut ac_u32 = u32::from(align_corners);
        let grid_x = checked_grid_1d(out_numel, OP)?;

        let mut args: [*mut c_void; 18] = [
            (&mut inp_ptr as *mut HipDevicePtr).cast(),
            (&mut grid_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut inp_off as *mut u64).cast(),
            (&mut grid_off as *mut u64).cast(),
            (&mut batch as *mut u32).cast(),
            (&mut channels as *mut u32).cast(),
            (&mut d_in as *mut u32).cast(),
            (&mut h_in as *mut u32).cast(),
            (&mut w_in as *mut u32).cast(),
            (&mut d_out as *mut u32).cast(),
            (&mut h_out as *mut u32).cast(),
            (&mut w_out as *mut u32).cast(),
            (&mut is_5d as *mut u32).cast(),
            (&mut mode_u32 as *mut u32).cast(),
            (&mut pad_u32 as *mut u32).cast(),
            (&mut ac_u32 as *mut u32).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_wave12_grid_sample_fwd` in `HIP_WAVE12_GRID_SAMPLE_SRC`;
        // all device buffers belong to `self.pool` and were bounds-verified above.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_wave12_grid_sample_fwd",
                HIP_WAVE12_GRID_SAMPLE_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_rocm(self) {
            mock_sim::sim_grid_sample_fwd(
                inp_buf.as_buf(),
                grid_buf.as_buf(),
                &out,
                inp_off_sz,
                grid_off_sz,
                in_d[0],
                in_d[1],
                d_in_v,
                h_in_v,
                w_in_v,
                d_out_v,
                h_out_v,
                w_out_v,
                is_5d_bool,
                mode,
                padding_mode,
                align_corners,
                input.dtype,
            )?;
        }
        Ok(out)
    }

    /// 18. Launches 4D/5D `fire_hip_wave12_grid_sample_bwd`, returning `(grad_input, grad_grid)`.
    pub fn run_wave12_grid_sample_bwd(
        &self,
        grad_out: TensorView<'_>,
        input: TensorView<'_>,
        grid: TensorView<'_>,
        mode: u32,
        padding_mode: u32,
        align_corners: bool,
    ) -> FireResult<(RocmBuffer, RocmBuffer)> {
        const OP: &str = "RocmContext::run_wave12_grid_sample_bwd";
        let (gs_mode, gs_pad) = decode_grid_sample_modes(mode, padding_mode, OP)?;
        let out_shape = validate_grid_sample_backward(
            &grad_out,
            &input,
            &grid,
            gs_mode,
            gs_pad,
            align_corners,
        )?;
        let mut dtype_code = rocm_float_dtype_code(input.dtype)?;
        let (go_buf, go_off_sz) = ensure_contiguous_rocm(self, &grad_out, OP, "grad_out")?;
        let (inp_buf, inp_off_sz) = ensure_contiguous_rocm(self, &input, OP, "input")?;
        let (grid_buf, grid_off_sz) = ensure_contiguous_rocm(self, &grid, OP, "grid")?;

        let in_numel = input.shape.checked_numel()?;
        let grid_numel = grid.shape.checked_numel()?;
        let grad_in_f32 = self.alloc_zeroed(checked_bytes(in_numel, 4, OP)?)?;
        let grad_grid =
            self.alloc_zeroed(checked_bytes(grid_numel, grid.dtype.byte_size(), OP)?)?;

        let is_5d_bool = input.shape.rank() == 5;
        let in_d = input.shape.dims();
        let o_d = out_shape.dims();
        let (d_in_v, h_in_v, w_in_v, d_out_v, h_out_v, w_out_v) = if is_5d_bool {
            (in_d[2], in_d[3], in_d[4], o_d[2], o_d[3], o_d[4])
        } else {
            (1, in_d[2], in_d[3], 1, o_d[2], o_d[3])
        };

        let spatial_total = in_d[0]
            .checked_mul(d_out_v)
            .and_then(|v| v.checked_mul(h_out_v))
            .and_then(|v| v.checked_mul(w_out_v))
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: spatial total overflow")))?;
        let has_work = spatial_total > 0 && grad_out.shape.checked_numel()? > 0 && in_numel > 0;

        if has_work {
            let mut go_ptr = go_buf.device_ptr();
            let mut inp_ptr = inp_buf.device_ptr();
            let mut grid_ptr = grid_buf.device_ptr();
            let mut gif_ptr = grad_in_f32.device_ptr();
            let mut gg_ptr = grad_grid.device_ptr();
            let mut go_off = checked_u64(go_off_sz, OP, "go_offset")?;
            let mut inp_off = checked_u64(inp_off_sz, OP, "inp_offset")?;
            let mut grid_off = checked_u64(grid_off_sz, OP, "grid_offset")?;
            let mut batch = checked_u32(in_d[0], OP, "batch")?;
            let mut channels = checked_u32(in_d[1], OP, "channels")?;
            let mut d_in = checked_u32(d_in_v, OP, "d_in")?;
            let mut h_in = checked_u32(h_in_v, OP, "h_in")?;
            let mut w_in = checked_u32(w_in_v, OP, "w_in")?;
            let mut d_out = checked_u32(d_out_v, OP, "d_out")?;
            let mut h_out = checked_u32(h_out_v, OP, "h_out")?;
            let mut w_out = checked_u32(w_out_v, OP, "w_out")?;
            let mut is_5d = u32::from(is_5d_bool);
            let mut mode_u32 = mode;
            let mut pad_u32 = padding_mode;
            let mut ac_u32 = u32::from(align_corners);
            let grid_x = checked_grid_1d(spatial_total, OP)?;

            let mut args: [*mut c_void; 21] = [
                (&mut go_ptr as *mut HipDevicePtr).cast(),
                (&mut inp_ptr as *mut HipDevicePtr).cast(),
                (&mut grid_ptr as *mut HipDevicePtr).cast(),
                (&mut gif_ptr as *mut HipDevicePtr).cast(),
                (&mut gg_ptr as *mut HipDevicePtr).cast(),
                (&mut go_off as *mut u64).cast(),
                (&mut inp_off as *mut u64).cast(),
                (&mut grid_off as *mut u64).cast(),
                (&mut batch as *mut u32).cast(),
                (&mut channels as *mut u32).cast(),
                (&mut d_in as *mut u32).cast(),
                (&mut h_in as *mut u32).cast(),
                (&mut w_in as *mut u32).cast(),
                (&mut d_out as *mut u32).cast(),
                (&mut h_out as *mut u32).cast(),
                (&mut w_out as *mut u32).cast(),
                (&mut is_5d as *mut u32).cast(),
                (&mut mode_u32 as *mut u32).cast(),
                (&mut pad_u32 as *mut u32).cast(),
                (&mut ac_u32 as *mut u32).cast(),
                (&mut dtype_code as *mut i32).cast(),
            ];

            // SAFETY: `args` matches `fire_hip_wave12_grid_sample_bwd` in
            // `HIP_WAVE12_GRID_SAMPLE_SRC`; buffers were bounds-verified above.
            unsafe {
                self.launch_cached_kernel(
                    "fire_hip_wave12_grid_sample_bwd",
                    HIP_WAVE12_GRID_SAMPLE_SRC,
                    &[],
                    [grid_x, 1, 1],
                    [BLOCK_1D, 1, 1],
                    0,
                    &mut args,
                )?;
            }
        }

        let grad_in = if input.dtype == DType::F32 {
            grad_in_f32
        } else {
            let casted =
                self.alloc_zeroed(checked_bytes(in_numel, input.dtype.byte_size(), OP)?)?;
            if in_numel > 0 {
                let mut src_ptr = grad_in_f32.device_ptr();
                let mut dst_ptr = casted.device_ptr();
                let mut n_u64 = checked_u64(in_numel, OP, "in_numel")?;
                let grid_x = checked_grid_1d(in_numel, OP)?;
                let mut cast_args: [*mut c_void; 4] = [
                    (&mut src_ptr as *mut HipDevicePtr).cast(),
                    (&mut dst_ptr as *mut HipDevicePtr).cast(),
                    (&mut n_u64 as *mut u64).cast(),
                    (&mut dtype_code as *mut i32).cast(),
                ];
                // SAFETY: `cast_args` matches `fire_hip_wave12_cast_f32_to_dtype` in
                // `HIP_WAVE12_GRID_SAMPLE_SRC`; both buffers belong to `self.pool`.
                unsafe {
                    self.launch_cached_kernel(
                        "fire_hip_wave12_cast_f32_to_dtype",
                        HIP_WAVE12_GRID_SAMPLE_SRC,
                        &[],
                        [grid_x, 1, 1],
                        [BLOCK_1D, 1, 1],
                        0,
                        &mut cast_args,
                    )?;
                }
            }
            casted
        };

        if is_mock_rocm(self) && has_work {
            mock_sim::sim_grid_sample_bwd(
                go_buf.as_buf(),
                inp_buf.as_buf(),
                grid_buf.as_buf(),
                &grad_in,
                &grad_grid,
                go_off_sz,
                inp_off_sz,
                grid_off_sz,
                in_d[0],
                in_d[1],
                d_in_v,
                h_in_v,
                w_in_v,
                d_out_v,
                h_out_v,
                w_out_v,
                is_5d_bool,
                mode,
                padding_mode,
                align_corners,
                input.dtype,
            )?;
        }
        Ok((grad_in, grad_grid))
    }

    /// 19. Launches 4D/5D `fire_hip_wave12_affine_grid`.
    pub fn run_wave12_affine_grid(
        &self,
        theta: TensorView<'_>,
        size: &[usize],
        align_corners: bool,
    ) -> FireResult<RocmBuffer> {
        const OP: &str = "RocmContext::run_wave12_affine_grid";
        let out_shape = validate_affine_grid(&theta, size)?;
        let mut dtype_code = rocm_float_dtype_code(theta.dtype)?;
        let (th_buf, th_off_sz) = ensure_contiguous_rocm(self, &theta, OP, "theta")?;

        let out_numel = out_shape.checked_numel()?;
        let out = self.alloc_zeroed(checked_bytes(out_numel, theta.dtype.byte_size(), OP)?)?;
        if out_numel == 0 {
            return Ok(out);
        }

        let is_5d_bool = size.len() == 5;
        let (n_v, d_v, h_v, w_v) = if is_5d_bool {
            (size[0], size[2], size[3], size[4])
        } else {
            (size[0], 1, size[2], size[3])
        };
        let total_pts = n_v
            .checked_mul(d_v)
            .and_then(|v| v.checked_mul(h_v))
            .and_then(|v| v.checked_mul(w_v))
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: grid points overflow")))?;

        let mut th_ptr = th_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut th_off = checked_u64(th_off_sz, OP, "th_offset")?;
        let mut batch = checked_u32(n_v, OP, "batch")?;
        let mut depth = checked_u32(d_v, OP, "depth")?;
        let mut height = checked_u32(h_v, OP, "height")?;
        let mut width = checked_u32(w_v, OP, "width")?;
        let mut is_5d = u32::from(is_5d_bool);
        let mut ac_u32 = u32::from(align_corners);
        let grid_x = checked_grid_1d(total_pts, OP)?;

        let mut args: [*mut c_void; 10] = [
            (&mut th_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut th_off as *mut u64).cast(),
            (&mut batch as *mut u32).cast(),
            (&mut depth as *mut u32).cast(),
            (&mut height as *mut u32).cast(),
            (&mut width as *mut u32).cast(),
            (&mut is_5d as *mut u32).cast(),
            (&mut ac_u32 as *mut u32).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_wave12_affine_grid` in `HIP_WAVE12_GRID_SAMPLE_SRC`;
        // all device buffers belong to `self.pool` and were bounds-verified above.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_wave12_affine_grid",
                HIP_WAVE12_GRID_SAMPLE_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_rocm(self) {
            mock_sim::sim_affine_grid(
                th_buf.as_buf(),
                &out,
                th_off_sz,
                n_v,
                d_v,
                h_v,
                w_v,
                is_5d_bool,
                align_corners,
                theta.dtype,
            )?;
        }
        Ok(out)
    }

    /// 20. Launches arbitrary-length 1D `fire_hip_wave12_fft1d` along `dim` producing `Complex64`.
    pub fn run_wave12_fft1d(
        &self,
        x: TensorView<'_>,
        dim: usize,
        inverse: bool,
        norm_scale: f64,
    ) -> FireResult<RocmBuffer> {
        const OP: &str = "RocmContext::run_wave12_fft1d";
        let (mut input_is_complex, mut dtype_code) = match x.dtype {
            DType::Complex64 => (1i32, 0i32),
            other => (0i32, rocm_float_dtype_code(other)?),
        };
        let (x_buf, x_off_sz) = ensure_contiguous_rocm(self, &x, OP, "x")?;
        let (outer, axis_len, inner) = validate_dim_and_layout(x.shape, dim, OP)?;
        let total = x.shape.checked_numel()?;
        let out = self.alloc_zeroed(checked_bytes(total, 8, OP)?)?;
        if total == 0 {
            return Ok(out);
        }

        let mut x_ptr = x_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut x_off = checked_u64(x_off_sz, OP, "x_offset")?;
        let mut outer_u64 = checked_u64(outer, OP, "outer")?;
        let mut axis_u64 = checked_u64(axis_len, OP, "axis_len")?;
        let mut inner_u64 = checked_u64(inner, OP, "inner")?;
        let mut inv_i32 = i32::from(inverse);
        let mut scale_f32 = norm_scale as f32;
        let grid_x = checked_grid_1d(total, OP)?;

        let mut args: [*mut c_void; 10] = [
            (&mut x_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut x_off as *mut u64).cast(),
            (&mut outer_u64 as *mut u64).cast(),
            (&mut axis_u64 as *mut u64).cast(),
            (&mut inner_u64 as *mut u64).cast(),
            (&mut input_is_complex as *mut i32).cast(),
            (&mut inv_i32 as *mut i32).cast(),
            (&mut scale_f32 as *mut f32).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_wave12_fft1d` in `HIP_WAVE12_FFT_SPMM_SRC`;
        // all device buffers belong to `self.pool` and were bounds-verified above.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_wave12_fft1d",
                HIP_WAVE12_FFT_SPMM_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_rocm(self) {
            mock_sim::sim_fft1d(
                x_buf.as_buf(),
                &out,
                x_off_sz,
                outer,
                axis_len,
                inner,
                input_is_complex != 0,
                inverse,
                norm_scale,
                x.dtype,
            )?;
        }
        Ok(out)
    }

    /// 21. Launches CSR sparse-dense matrix multiplication `fire_hip_wave12_csr_spmm`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_wave12_csr_spmm(
        &self,
        crow_indices: TensorView<'_>,
        col_indices: TensorView<'_>,
        values: TensorView<'_>,
        rhs: TensorView<'_>,
        m: usize,
        k: usize,
        n: usize,
    ) -> FireResult<RocmBuffer> {
        const OP: &str = "RocmContext::run_wave12_csr_spmm";
        let _out_shape = validate_csr_spmm(&crow_indices, &col_indices, &values, &rhs, m, k, n)?;
        let mut dtype_code = rocm_float_dtype_code(values.dtype)?;
        let mut crow_i64 = index_is_i64(crow_indices.dtype, OP, "crow_indices")?;
        let mut col_i64 = index_is_i64(col_indices.dtype, OP, "col_indices")?;

        let (crow_buf, crow_off_sz) =
            ensure_contiguous_rocm(self, &crow_indices, OP, "crow_indices")?;
        let (col_buf, col_off_sz) = ensure_contiguous_rocm(self, &col_indices, OP, "col_indices")?;
        let (val_buf, val_off_sz) = ensure_contiguous_rocm(self, &values, OP, "values")?;
        let rhs_buf = require_rocm_view(self, &rhs, OP, "rhs", false)?;

        let total = m
            .checked_mul(n)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: m*n overflow")))?;
        let out = self.alloc_zeroed(checked_bytes(total, values.dtype.byte_size(), OP)?)?;
        if m == 0 {
            return Ok(out);
        }

        let nnz = values.shape.dims()[0];
        let rhs_s = rhs.strides.as_slice();
        let err_flag = self.alloc_zeroed(4)?;
        let launch_work = if n == 0 { m } else { total };

        let mut crow_ptr = crow_buf.device_ptr();
        let mut col_ptr = col_buf.device_ptr();
        let mut val_ptr = val_buf.device_ptr();
        let mut rhs_ptr = rhs_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut err_ptr = err_flag.device_ptr();
        let mut crow_off = checked_u64(crow_off_sz, OP, "crow_offset")?;
        let mut col_off = checked_u64(col_off_sz, OP, "col_offset")?;
        let mut val_off = checked_u64(val_off_sz, OP, "val_offset")?;
        let mut rhs_off = checked_u64(rhs.offset, OP, "rhs_offset")?;
        let mut rhs_sr = checked_u64(rhs_s[0], OP, "rhs_stride_r")?;
        let mut rhs_sc = checked_u64(rhs_s[1], OP, "rhs_stride_c")?;
        let mut m_u64 = checked_u64(m, OP, "m")?;
        let mut k_u64 = checked_u64(k, OP, "k")?;
        let mut n_u64 = checked_u64(n, OP, "n")?;
        let mut nnz_u64 = checked_u64(nnz, OP, "nnz")?;
        let grid_x = checked_grid_1d(launch_work, OP)?;

        let mut args: [*mut c_void; 19] = [
            (&mut crow_ptr as *mut HipDevicePtr).cast(),
            (&mut col_ptr as *mut HipDevicePtr).cast(),
            (&mut val_ptr as *mut HipDevicePtr).cast(),
            (&mut rhs_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut err_ptr as *mut HipDevicePtr).cast(),
            (&mut crow_off as *mut u64).cast(),
            (&mut col_off as *mut u64).cast(),
            (&mut val_off as *mut u64).cast(),
            (&mut rhs_off as *mut u64).cast(),
            (&mut rhs_sr as *mut u64).cast(),
            (&mut rhs_sc as *mut u64).cast(),
            (&mut m_u64 as *mut u64).cast(),
            (&mut k_u64 as *mut u64).cast(),
            (&mut n_u64 as *mut u64).cast(),
            (&mut nnz_u64 as *mut u64).cast(),
            (&mut crow_i64 as *mut i32).cast(),
            (&mut col_i64 as *mut i32).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_wave12_csr_spmm` in `HIP_WAVE12_FFT_SPMM_SRC`;
        // all device buffers belong to `self.pool` and were bounds-verified above.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_wave12_csr_spmm",
                HIP_WAVE12_FFT_SPMM_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_rocm(self) {
            mock_sim::sim_csr_spmm(
                crow_buf.as_buf(),
                col_buf.as_buf(),
                val_buf.as_buf(),
                rhs_buf,
                &out,
                crow_off_sz,
                col_off_sz,
                val_off_sz,
                rhs.offset,
                rhs_s[0],
                rhs_s[1],
                m,
                k,
                n,
                nnz,
                crow_indices.dtype,
                col_indices.dtype,
                values.dtype,
            )?;
        } else {
            check_csr_spmm_err_flag(&err_flag, OP, k, nnz)?;
        }
        Ok(out)
    }
}

// ============================================================================
// Mock ROCm Context Mathematical Simulator (Only Active for `"Mock ROCm GPU"`)
// ============================================================================

mod mock_sim {
    use std::cmp::Ordering;
    use std::f64::consts::PI;

    use fire_types::{DType, FireError, FireResult, Shape, Strides};

    use super::{read_float_at, write_float_at};
    use crate::rocm::pool::RocmBuffer;
    use crate::TensorView;

    #[inline]
    fn read_i64_at(bytes: &[u8], dtype: DType, idx: usize) -> FireResult<i64> {
        let es = dtype.byte_size();
        let s = idx
            .checked_mul(es)
            .ok_or_else(|| FireError::OutOfBounds("mock read_i64_at overflow".into()))?;
        let e = s
            .checked_add(es)
            .ok_or_else(|| FireError::OutOfBounds("mock read_i64_at end overflow".into()))?;
        if e > bytes.len() {
            return Err(FireError::OutOfBounds("mock read_i64_at OOB".into()));
        }
        match dtype {
            DType::I64 => Ok(i64::from_le_bytes([
                bytes[s],
                bytes[s + 1],
                bytes[s + 2],
                bytes[s + 3],
                bytes[s + 4],
                bytes[s + 5],
                bytes[s + 6],
                bytes[s + 7],
            ])),
            DType::I32 => Ok(i64::from(i32::from_le_bytes([
                bytes[s],
                bytes[s + 1],
                bytes[s + 2],
                bytes[s + 3],
            ]))),
            DType::I8 => Ok(i64::from(bytes[s] as i8)),
            DType::U8 => Ok(i64::from(bytes[s])),
            DType::I16 => Ok(i64::from(i16::from_le_bytes([bytes[s], bytes[s + 1]]))),
            DType::U16 => Ok(i64::from(u16::from_le_bytes([bytes[s], bytes[s + 1]]))),
            DType::U32 => Ok(i64::from(u32::from_le_bytes([
                bytes[s],
                bytes[s + 1],
                bytes[s + 2],
                bytes[s + 3],
            ]))),
            DType::U64 => Ok(u64::from_le_bytes([
                bytes[s],
                bytes[s + 1],
                bytes[s + 2],
                bytes[s + 3],
                bytes[s + 4],
                bytes[s + 5],
                bytes[s + 6],
                bytes[s + 7],
            ]) as i64),
            DType::Bool => Ok(i64::from(bytes[s] != 0)),
            other => Err(FireError::DTypeMismatch(format!(
                "mock read_i64_at unsupported dtype {other}"
            ))),
        }
    }

    #[inline]
    fn write_i64_at(bytes: &mut [u8], dtype: DType, idx: usize, val: i64) -> FireResult<()> {
        let es = dtype.byte_size();
        let s = idx
            .checked_mul(es)
            .ok_or_else(|| FireError::OutOfBounds("mock write_i64_at overflow".into()))?;
        let e = s
            .checked_add(es)
            .ok_or_else(|| FireError::OutOfBounds("mock write_i64_at end overflow".into()))?;
        if e > bytes.len() {
            return Err(FireError::OutOfBounds("mock write_i64_at OOB".into()));
        }
        match dtype {
            DType::I64 => bytes[s..e].copy_from_slice(&val.to_le_bytes()),
            DType::I32 => bytes[s..e].copy_from_slice(&(val as i32).to_le_bytes()),
            DType::I8 => bytes[s] = (val as i8) as u8,
            DType::U8 => bytes[s] = val as u8,
            DType::I16 => bytes[s..e].copy_from_slice(&(val as i16).to_le_bytes()),
            DType::U16 => bytes[s..e].copy_from_slice(&(val as u16).to_le_bytes()),
            DType::U32 => bytes[s..e].copy_from_slice(&(val as u32).to_le_bytes()),
            DType::U64 => bytes[s..e].copy_from_slice(&(val as u64).to_le_bytes()),
            DType::Bool => bytes[s] = u8::from(val != 0),
            other => {
                return Err(FireError::DTypeMismatch(format!(
                    "mock write_i64_at unsupported dtype {other}"
                )));
            }
        }
        Ok(())
    }

    #[inline]
    fn quantize_f32(v: f32, dtype: DType) -> f32 {
        match dtype {
            DType::F16 => DType::f16_bits_to_f32(DType::f32_to_f16_bits(v)),
            DType::BF16 => DType::bf16_bits_to_f32(DType::f32_to_bf16_bits(v)),
            DType::F8E4M3Fn => DType::f8e4m3fn_bits_to_f32(DType::f32_to_f8e4m3fn_bits(v)),
            DType::F8E5M2 => DType::f8e5m2_bits_to_f32(DType::f32_to_f8e5m2_bits(v)),
            _ => v,
        }
    }

    pub(super) fn sim_logsumexp_fwd(
        x_buf: &RocmBuffer,
        out_buf: &RocmBuffer,
        x_off: usize,
        outer: usize,
        axis: usize,
        inner: usize,
        dtype: DType,
    ) -> FireResult<()> {
        let xb = x_buf.read_to_host_bytes()?;
        let slices = outer * inner;
        let mut ob = vec![0u8; slices * dtype.byte_size()];
        for s in 0..slices {
            if axis == 0 {
                write_float_at(&mut ob, dtype, s, f32::NEG_INFINITY)?;
                continue;
            }
            let o = s / inner;
            let i = s % inner;
            let base = x_off + o * axis * inner + i;
            let mut m = read_float_at(&xb, dtype, base)?;
            let mut has_nan = m.is_nan();
            for a in 1..axis {
                let v = read_float_at(&xb, dtype, base + a * inner)?;
                if v.is_nan() {
                    has_nan = true;
                    break;
                }
                if v > m {
                    m = v;
                }
            }
            let res = if has_nan {
                f32::NAN
            } else if m.is_infinite() {
                m
            } else {
                let mut sum = 0.0f32;
                for a in 0..axis {
                    let v = read_float_at(&xb, dtype, base + a * inner)?;
                    sum += (v - m).exp();
                }
                m + sum.ln()
            };
            write_float_at(&mut ob, dtype, s, res)?;
        }
        out_buf.write_from_host_bytes(&ob)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn sim_logsumexp_bwd(
        g_buf: &RocmBuffer,
        x_buf: &RocmBuffer,
        lse_buf: &RocmBuffer,
        gx_buf: &RocmBuffer,
        g_off: usize,
        x_off: usize,
        lse_off: usize,
        outer: usize,
        axis: usize,
        inner: usize,
        dtype: DType,
    ) -> FireResult<()> {
        let gb = g_buf.read_to_host_bytes()?;
        let xb = x_buf.read_to_host_bytes()?;
        let lb = lse_buf.read_to_host_bytes()?;
        let total = outer * axis * inner;
        let mut gxb = vec![0u8; total * dtype.byte_size()];
        for flat in 0..total {
            let i = flat % inner;
            let o = (flat / inner) / axis;
            let slice = o * inner + i;
            let g = read_float_at(&gb, dtype, g_off + slice)?;
            let xv = read_float_at(&xb, dtype, x_off + flat)?;
            let lv = read_float_at(&lb, dtype, lse_off + slice)?;
            let res = if g.is_nan() || xv.is_nan() || lv.is_nan() {
                f32::NAN
            } else if lv.is_infinite() && lv < 0.0 {
                0.0
            } else {
                g * (xv - lv).exp()
            };
            write_float_at(&mut gxb, dtype, flat, res)?;
        }
        gx_buf.write_from_host_bytes(&gxb)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn sim_amax_amin_fwd(
        x_buf: &RocmBuffer,
        out_buf: &RocmBuffer,
        x_off: usize,
        outer: usize,
        axis: usize,
        inner: usize,
        is_max: bool,
        dtype: DType,
    ) -> FireResult<()> {
        let xb = x_buf.read_to_host_bytes()?;
        let slices = outer * inner;
        let mut ob = vec![0u8; slices * dtype.byte_size()];
        for s in 0..slices {
            let o = s / inner;
            let i = s % inner;
            let base = x_off + o * axis * inner + i;
            if dtype.is_floating_point() {
                let mut best = read_float_at(&xb, dtype, base)?;
                for a in 1..axis {
                    let v = read_float_at(&xb, dtype, base + a * inner)?;
                    if v.is_nan() {
                        best = v;
                        break;
                    }
                    if !best.is_nan() && ((is_max && v > best) || (!is_max && v < best)) {
                        best = v;
                    }
                }
                write_float_at(&mut ob, dtype, s, best)?;
            } else {
                let mut best = read_i64_at(&xb, dtype, base)?;
                for a in 1..axis {
                    let v = read_i64_at(&xb, dtype, base + a * inner)?;
                    if (is_max && v > best) || (!is_max && v < best) {
                        best = v;
                    }
                }
                write_i64_at(&mut ob, dtype, s, best)?;
            }
        }
        out_buf.write_from_host_bytes(&ob)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn sim_amax_amin_bwd(
        g_buf: &RocmBuffer,
        x_buf: &RocmBuffer,
        y_buf: &RocmBuffer,
        gx_buf: &RocmBuffer,
        g_off: usize,
        x_off: usize,
        y_off: usize,
        outer: usize,
        axis: usize,
        inner: usize,
        dtype: DType,
    ) -> FireResult<()> {
        let gb = g_buf.read_to_host_bytes()?;
        let xb = x_buf.read_to_host_bytes()?;
        let yb = y_buf.read_to_host_bytes()?;
        let total = outer * axis * inner;
        let mut gxb = vec![0u8; total * dtype.byte_size()];
        for s in 0..(outer * inner) {
            let o = s / inner;
            let i = s % inner;
            let base_out = o * axis * inner + i;
            let base_x = x_off + base_out;
            let g = read_float_at(&gb, dtype, g_off + s)?;
            let yv = read_float_at(&yb, dtype, y_off + s)?;
            if yv.is_nan() {
                for a in 0..axis {
                    write_float_at(&mut gxb, dtype, base_out + a * inner, f32::NAN)?;
                }
                continue;
            }
            let mut ties = 0usize;
            for a in 0..axis {
                let xv = read_float_at(&xb, dtype, base_x + a * inner)?;
                if xv == yv {
                    ties += 1;
                }
            }
            if ties == 0 {
                for a in 0..axis {
                    write_float_at(&mut gxb, dtype, base_out + a * inner, f32::NAN)?;
                }
                continue;
            }
            let share = g / (ties as f32);
            let zero_share = 0.0f32 * share;
            for a in 0..axis {
                let xv = read_float_at(&xb, dtype, base_x + a * inner)?;
                write_float_at(
                    &mut gxb,
                    dtype,
                    base_out + a * inner,
                    if xv == yv { share } else { zero_share },
                )?;
            }
        }
        gx_buf.write_from_host_bytes(&gxb)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn sim_nan_reduce(
        x_buf: &RocmBuffer,
        out_buf: &RocmBuffer,
        x_off: usize,
        outer: usize,
        axis: usize,
        inner: usize,
        is_mean: bool,
        dtype: DType,
    ) -> FireResult<()> {
        let xb = x_buf.read_to_host_bytes()?;
        let slices = outer * inner;
        let mut ob = vec![0u8; slices * dtype.byte_size()];
        for s in 0..slices {
            let o = s / inner;
            let i = s % inner;
            let base = x_off + o * axis * inner + i;
            if dtype.is_floating_point() {
                let mut sum = 0.0f32;
                let mut cnt = 0usize;
                for a in 0..axis {
                    let v = read_float_at(&xb, dtype, base + a * inner)?;
                    if !v.is_nan() {
                        sum += v;
                        cnt += 1;
                    }
                }
                let res = if is_mean {
                    if cnt == 0 {
                        f32::NAN
                    } else {
                        sum / (cnt as f32)
                    }
                } else {
                    sum
                };
                write_float_at(&mut ob, dtype, s, res)?;
            } else {
                let mut sum = 0i64;
                for a in 0..axis {
                    sum = sum.wrapping_add(read_i64_at(&xb, dtype, base + a * inner)?);
                }
                write_i64_at(&mut ob, dtype, s, sum)?;
            }
        }
        out_buf.write_from_host_bytes(&ob)
    }

    pub(super) fn sim_prod_fwd(
        x_buf: &RocmBuffer,
        out_buf: &RocmBuffer,
        x_off: usize,
        outer: usize,
        axis: usize,
        inner: usize,
        dtype: DType,
    ) -> FireResult<()> {
        let xb = x_buf.read_to_host_bytes()?;
        let slices = outer * inner;
        let mut ob = vec![0u8; slices * dtype.byte_size()];
        for s in 0..slices {
            let o = s / inner;
            let i = s % inner;
            let base = x_off + o * axis * inner + i;
            if dtype.is_floating_point() {
                let mut acc = 1.0f32;
                for a in 0..axis {
                    acc *= read_float_at(&xb, dtype, base + a * inner)?;
                }
                write_float_at(&mut ob, dtype, s, acc)?;
            } else {
                let mut acc = 1i64;
                for a in 0..axis {
                    acc = acc.wrapping_mul(read_i64_at(&xb, dtype, base + a * inner)?);
                }
                write_i64_at(&mut ob, dtype, s, acc)?;
            }
        }
        out_buf.write_from_host_bytes(&ob)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn sim_prod_bwd(
        g_buf: &RocmBuffer,
        x_buf: &RocmBuffer,
        gx_buf: &RocmBuffer,
        g_off: usize,
        x_off: usize,
        outer: usize,
        axis: usize,
        inner: usize,
        dtype: DType,
    ) -> FireResult<()> {
        let gb = g_buf.read_to_host_bytes()?;
        let xb = x_buf.read_to_host_bytes()?;
        let total = outer * axis * inner;
        let mut gxb = vec![0u8; total * dtype.byte_size()];
        for s in 0..(outer * inner) {
            let o = s / inner;
            let i = s % inner;
            let base_out = o * axis * inner + i;
            let base_x = x_off + base_out;
            let g = read_float_at(&gb, dtype, g_off + s)?;
            let mut zc = 0usize;
            let mut nzp = 1.0f32;
            for a in 0..axis {
                let v = read_float_at(&xb, dtype, base_x + a * inner)?;
                if v == 0.0 {
                    zc += 1;
                } else {
                    nzp *= v;
                }
            }
            for a in 0..axis {
                let v = read_float_at(&xb, dtype, base_x + a * inner)?;
                let prod_other = if nzp.is_finite() && nzp != 0.0 && v.is_finite() {
                    if v == 0.0 {
                        if zc == 1 {
                            nzp
                        } else {
                            0.0
                        }
                    } else if zc > 0 {
                        0.0
                    } else {
                        nzp / v
                    }
                } else {
                    let mut p = 1.0f32;
                    for j in 0..axis {
                        if j != a {
                            p *= read_float_at(&xb, dtype, base_x + j * inner)?;
                        }
                    }
                    p
                };
                write_float_at(&mut gxb, dtype, base_out + a * inner, g * prod_other)?;
            }
        }
        gx_buf.write_from_host_bytes(&gxb)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn sim_addcmul_addcdiv(
        in_buf: &RocmBuffer,
        t1_buf: &RocmBuffer,
        t2_buf: &RocmBuffer,
        out_buf: &RocmBuffer,
        out_shape: &Shape,
        in_strides: &Strides,
        t1_strides: &Strides,
        t2_strides: &Strides,
        in_off: usize,
        t1_off: usize,
        t2_off: usize,
        value: f32,
        is_div: bool,
        dtype: DType,
    ) -> FireResult<()> {
        let ib = in_buf.read_to_host_bytes()?;
        let b1 = t1_buf.read_to_host_bytes()?;
        let b2 = t2_buf.read_to_host_bytes()?;
        let n = out_shape.numel();
        let mut ob = vec![0u8; n * dtype.byte_size()];
        for flat in 0..n {
            let pi = in_strides.offset_for_flat(out_shape, in_off, flat);
            let p1 = t1_strides.offset_for_flat(out_shape, t1_off, flat);
            let p2 = t2_strides.offset_for_flat(out_shape, t2_off, flat);
            let vi = read_float_at(&ib, dtype, pi)?;
            let v1 = read_float_at(&b1, dtype, p1)?;
            let v2 = read_float_at(&b2, dtype, p2)?;
            let term = if is_div { v1 / v2 } else { v1 * v2 };
            write_float_at(&mut ob, dtype, flat, vi + value * term)?;
        }
        out_buf.write_from_host_bytes(&ob)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn sim_predicates(
        x_buf: &RocmBuffer,
        out_buf: &RocmBuffer,
        x_off: usize,
        n: usize,
        op_code: u32,
        nan_v: f32,
        posinf_v: f32,
        neginf_v: f32,
        dtype: DType,
    ) -> FireResult<()> {
        let xb = x_buf.read_to_host_bytes()?;
        if op_code == 5 {
            let mut ob = vec![0u8; n * dtype.byte_size()];
            for i in 0..n {
                if dtype.is_floating_point() {
                    let v = read_float_at(&xb, dtype, x_off + i)?;
                    let r = if v.is_nan() {
                        nan_v
                    } else if v.is_infinite() {
                        if v.is_sign_positive() {
                            posinf_v
                        } else {
                            neginf_v
                        }
                    } else {
                        v
                    };
                    write_float_at(&mut ob, dtype, i, r)?;
                } else {
                    let iv = read_i64_at(&xb, dtype, x_off + i)?;
                    write_i64_at(&mut ob, dtype, i, iv)?;
                }
            }
            return out_buf.write_from_host_bytes(&ob);
        }

        let mut ob = vec![0u8; n];
        for (i, slot) in ob.iter_mut().enumerate() {
            let res = if dtype.is_floating_point() {
                let v = read_float_at(&xb, dtype, x_off + i)?;
                match op_code {
                    0 => v.is_nan(),
                    1 => v.is_infinite(),
                    2 => v.is_finite(),
                    3 => v.is_infinite() && v > 0.0,
                    4 => v.is_infinite() && v < 0.0,
                    6 => v == 0.0 || (v.is_finite() && v.abs() <= posinf_v),
                    7 => (v.to_bits() & 0x8000_0000) != 0,
                    _ => false,
                }
            } else {
                match op_code {
                    2 => true,
                    6 => (read_i64_at(&xb, dtype, x_off + i)? as f32).abs() <= posinf_v,
                    7 => {
                        if matches!(dtype, DType::U8 | DType::Bool) {
                            false
                        } else {
                            read_i64_at(&xb, dtype, x_off + i)? < 0
                        }
                    }
                    _ => false,
                }
            };
            *slot = u8::from(res);
        }
        out_buf.write_from_host_bytes(&ob)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn sim_scatter_reduce_fwd(
        dst_buf: &RocmBuffer,
        idx_buf: &RocmBuffer,
        src_buf: &RocmBuffer,
        out_buf: &RocmBuffer,
        dst: &TensorView<'_>,
        dst_off: usize,
        dim: usize,
        index: &TensorView<'_>,
        idx_off: usize,
        src: &TensorView<'_>,
        src_off: usize,
        mode: u32,
        include_self: bool,
        unsigned_u64_div: bool,
    ) -> FireResult<()> {
        let db = dst_buf.read_to_host_bytes()?;
        let kb = idx_buf.read_to_host_bytes()?;
        let sb = src_buf.read_to_host_bytes()?;
        let dst_numel = dst.shape.numel();
        let rank = dst.shape.rank();
        let dst_dims = dst.shape.dims();
        let idx_dims = index.shape.dims();
        let dst_s = Strides::contiguous(dst.shape);
        let idx_s = Strides::contiguous(index.shape);
        let src_s = Strides::contiguous(src.shape);
        let dst_dim_len = if rank == 0 { 1 } else { dst_dims[dim] };
        let inc = usize::from(include_self);

        let mut counts = vec![0usize; dst_numel];
        if dst.dtype.is_floating_point() {
            let mut acc = vec![0.0f32; dst_numel];
            for (p, slot) in acc.iter_mut().enumerate() {
                *slot = read_float_at(&db, dst.dtype, dst_off + p)?;
            }
            for flat in 0..index.shape.numel() {
                let mut rem = flat;
                let mut dst_pos = 0usize;
                let mut src_pos = 0usize;
                let raw = read_i64_at(&kb, index.dtype, idx_off + flat)?;
                if raw < 0 || (raw as usize) >= dst_dim_len {
                    return Err(FireError::OutOfBounds(format!(
                        "scatter_reduce_fwd: index {raw} out of bounds for dim len {dst_dim_len}"
                    )));
                }
                if rank > 0 {
                    for d in (0..rank).rev() {
                        let sz = idx_dims[d];
                        let c = rem % sz;
                        rem /= sz;
                        src_pos += c * src_s.as_slice()[d];
                        let dc = if d == dim { raw as usize } else { c };
                        dst_pos += dc * dst_s.as_slice()[d];
                    }
                }
                let sv = read_float_at(&sb, src.dtype, src_off + src_pos)?;
                let c = counts[dst_pos];
                if c == 0 && !include_self {
                    acc[dst_pos] = sv;
                } else {
                    let cur = acc[dst_pos];
                    acc[dst_pos] = match mode {
                        0 | 2 => cur + sv,
                        1 => cur * sv,
                        3 => {
                            if cur.is_nan() || sv.is_nan() {
                                f32::NAN
                            } else {
                                cur.max(sv)
                            }
                        }
                        _ => {
                            if cur.is_nan() || sv.is_nan() {
                                f32::NAN
                            } else {
                                cur.min(sv)
                            }
                        }
                    };
                }
                counts[dst_pos] = c + 1;
            }
            let mut ob = vec![0u8; dst_numel * dst.dtype.byte_size()];
            for p in 0..dst_numel {
                let mut v = acc[p];
                if mode == 2 && counts[p] > 0 {
                    v /= (counts[p] + inc) as f32;
                }
                write_float_at(&mut ob, dst.dtype, p, v)?;
            }
            out_buf.write_from_host_bytes(&ob)
        } else {
            let mut acc = vec![0i64; dst_numel];
            for (p, slot) in acc.iter_mut().enumerate() {
                *slot = read_i64_at(&db, dst.dtype, dst_off + p)?;
            }
            for flat in 0..index.shape.numel() {
                let mut rem = flat;
                let mut dst_pos = 0usize;
                let mut src_pos = 0usize;
                let raw = read_i64_at(&kb, index.dtype, idx_off + flat)?;
                if raw < 0 || (raw as usize) >= dst_dim_len {
                    return Err(FireError::OutOfBounds(format!(
                        "scatter_reduce_fwd: index {raw} out of bounds for dim len {dst_dim_len}"
                    )));
                }
                if rank > 0 {
                    for d in (0..rank).rev() {
                        let sz = idx_dims[d];
                        let c = rem % sz;
                        rem /= sz;
                        src_pos += c * src_s.as_slice()[d];
                        let dc = if d == dim { raw as usize } else { c };
                        dst_pos += dc * dst_s.as_slice()[d];
                    }
                }
                let sv = read_i64_at(&sb, src.dtype, src_off + src_pos)?;
                let c = counts[dst_pos];
                if c == 0 && !include_self {
                    acc[dst_pos] = sv;
                } else {
                    let cur = acc[dst_pos];
                    acc[dst_pos] = match mode {
                        0 | 2 => cur.wrapping_add(sv),
                        1 => cur.wrapping_mul(sv),
                        3 => cur.max(sv),
                        _ => cur.min(sv),
                    };
                }
                counts[dst_pos] = c + 1;
            }
            let mut ob = vec![0u8; dst_numel * dst.dtype.byte_size()];
            for p in 0..dst_numel {
                let mut v = acc[p];
                if mode == 2 && counts[p] > 0 {
                    let denom = (counts[p] + inc) as u64;
                    if unsigned_u64_div {
                        v = ((v as u64) / denom) as i64;
                    } else {
                        v /= denom as i64;
                    }
                }
                write_i64_at(&mut ob, dst.dtype, p, v)?;
            }
            let _ = idx_s;
            out_buf.write_from_host_bytes(&ob)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn sim_scatter_reduce_bwd(
        g_buf: &RocmBuffer,
        o_buf: &RocmBuffer,
        dst_buf: &RocmBuffer,
        idx_buf: &RocmBuffer,
        src_buf: &RocmBuffer,
        grad_dst_buf: &RocmBuffer,
        grad_src_buf: &RocmBuffer,
        grad_out: &TensorView<'_>,
        g_off: usize,
        out: &TensorView<'_>,
        o_off: usize,
        dst: &TensorView<'_>,
        dst_off: usize,
        dim: usize,
        index: &TensorView<'_>,
        idx_off: usize,
        src: &TensorView<'_>,
        src_off: usize,
        mode: u32,
        include_self: bool,
    ) -> FireResult<()> {
        let gb = g_buf.read_to_host_bytes()?;
        let ob = o_buf.read_to_host_bytes()?;
        let db = dst_buf.read_to_host_bytes()?;
        let kb = idx_buf.read_to_host_bytes()?;
        let sb = src_buf.read_to_host_bytes()?;

        let dst_numel = dst.shape.numel();
        let src_numel = src.shape.numel();
        let rank = dst.shape.rank();
        let dst_dims = dst.shape.dims();
        let idx_dims = index.shape.dims();
        let dst_s = Strides::contiguous(dst.shape);
        let src_s = Strides::contiguous(src.shape);
        let dst_dim_len = if rank == 0 { 1 } else { dst_dims[dim] };
        let inc = usize::from(include_self);

        let mut counts = vec![0usize; dst_numel];
        let mut aux_cnt = vec![0usize; dst_numel];
        let mut nz_prod = vec![1.0f32; dst_numel];
        let mut mapped: Vec<(usize, usize)> = Vec::with_capacity(index.shape.numel());

        for flat in 0..index.shape.numel() {
            let raw = read_i64_at(&kb, index.dtype, idx_off + flat)?;
            if raw < 0 || (raw as usize) >= dst_dim_len {
                return Err(FireError::OutOfBounds(format!(
                    "scatter_reduce_bwd: index {raw} out of bounds for dim len {dst_dim_len}"
                )));
            }
            let mut rem = flat;
            let mut dst_pos = 0usize;
            let mut src_pos = 0usize;
            if rank > 0 {
                for d in (0..rank).rev() {
                    let sz = idx_dims[d];
                    let c = rem % sz;
                    rem /= sz;
                    src_pos += c * src_s.as_slice()[d];
                    let dc = if d == dim { raw as usize } else { c };
                    dst_pos += dc * dst_s.as_slice()[d];
                }
            }
            mapped.push((dst_pos, src_pos));
            counts[dst_pos] += 1;
            let sv = read_float_at(&sb, src.dtype, src_off + src_pos)?;
            if mode == 3 || mode == 4 {
                let ov = read_float_at(&ob, out.dtype, o_off + dst_pos)?;
                if sv == ov {
                    aux_cnt[dst_pos] += 1;
                }
            } else if mode == 1 {
                if sv == 0.0 {
                    aux_cnt[dst_pos] += 1;
                } else {
                    nz_prod[dst_pos] *= sv;
                }
            }
        }

        let mut gd_bytes = vec![0u8; dst_numel * dst.dtype.byte_size()];
        for dst_pos in 0..dst_numel {
            let g = read_float_at(&gb, grad_out.dtype, g_off + dst_pos)?;
            let ov = read_float_at(&ob, out.dtype, o_off + dst_pos)?;
            let c = counts[dst_pos];
            let gd = if c == 0 {
                if (mode == 3 || mode == 4) && ov.is_nan() {
                    f32::NAN
                } else {
                    g
                }
            } else {
                match mode {
                    0 => {
                        if include_self {
                            g
                        } else {
                            0.0
                        }
                    }
                    2 => {
                        if include_self {
                            g / ((c + 1) as f32)
                        } else {
                            0.0
                        }
                    }
                    3 | 4 => {
                        if include_self {
                            if ov.is_nan() {
                                f32::NAN
                            } else {
                                let iv = read_float_at(&db, dst.dtype, dst_off + dst_pos)?;
                                if iv == ov {
                                    aux_cnt[dst_pos] += 1;
                                }
                                let tc = aux_cnt[dst_pos];
                                if iv == ov && tc > 0 {
                                    g / (tc as f32)
                                } else {
                                    0.0
                                }
                            }
                        } else {
                            0.0
                        }
                    }
                    _ => {
                        if include_self {
                            let iv = read_float_at(&db, dst.dtype, dst_off + dst_pos)?;
                            if iv == 0.0 {
                                aux_cnt[dst_pos] += 1;
                            } else {
                                nz_prod[dst_pos] *= iv;
                            }
                            let nzp = nz_prod[dst_pos];
                            let zc = aux_cnt[dst_pos];
                            let prod_other = if nzp.is_finite() && nzp != 0.0 && iv.is_finite() {
                                if iv == 0.0 {
                                    if zc == 1 {
                                        nzp
                                    } else {
                                        0.0
                                    }
                                } else if zc > 0 {
                                    0.0
                                } else {
                                    nzp / iv
                                }
                            } else {
                                let mut p = 1.0f32;
                                for &(dp, sp) in &mapped {
                                    if dp == dst_pos {
                                        p *= read_float_at(&sb, src.dtype, src_off + sp)?;
                                    }
                                }
                                p
                            };
                            g * prod_other
                        } else {
                            0.0
                        }
                    }
                }
            };
            write_float_at(&mut gd_bytes, dst.dtype, dst_pos, gd)?;
        }

        let mut gs_bytes = vec![0u8; src_numel * src.dtype.byte_size()];
        for (idx_i, &(dst_pos, src_pos)) in mapped.iter().enumerate() {
            let g = read_float_at(&gb, grad_out.dtype, g_off + dst_pos)?;
            let gs = match mode {
                0 => g,
                2 => g / ((counts[dst_pos] + inc) as f32),
                3 | 4 => {
                    let sv = read_float_at(&sb, src.dtype, src_off + src_pos)?;
                    let ov = read_float_at(&ob, out.dtype, o_off + dst_pos)?;
                    if ov.is_nan() {
                        f32::NAN
                    } else {
                        let tc = aux_cnt[dst_pos];
                        if sv == ov && tc > 0 {
                            g / (tc as f32)
                        } else {
                            0.0
                        }
                    }
                }
                _ => {
                    let sv = read_float_at(&sb, src.dtype, src_off + src_pos)?;
                    let nzp = nz_prod[dst_pos];
                    let zc = aux_cnt[dst_pos];
                    let prod_other = if nzp.is_finite() && nzp != 0.0 && sv.is_finite() {
                        if sv == 0.0 {
                            if zc == 1 {
                                nzp
                            } else {
                                0.0
                            }
                        } else if zc > 0 {
                            0.0
                        } else {
                            nzp / sv
                        }
                    } else {
                        let mut p = if include_self {
                            read_float_at(&db, dst.dtype, dst_off + dst_pos)?
                        } else {
                            1.0
                        };
                        for (j, &(dp, sp)) in mapped.iter().enumerate() {
                            if j != idx_i && dp == dst_pos {
                                p *= read_float_at(&sb, src.dtype, src_off + sp)?;
                            }
                        }
                        p
                    };
                    g * prod_other
                }
            };
            write_float_at(&mut gs_bytes, src.dtype, src_pos, gs)?;
        }

        grad_dst_buf.write_from_host_bytes(&gd_bytes)?;
        grad_src_buf.write_from_host_bytes(&gs_bytes)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn sim_segment_reduce_fwd(
        d_buf: &RocmBuffer,
        l_buf: &RocmBuffer,
        out_buf: &RocmBuffer,
        d_off: usize,
        l_off: usize,
        axis_len: usize,
        num_segs: usize,
        inner: usize,
        mode: u32,
        initial: Option<f64>,
        init_i64_override: Option<i64>,
        len_dtype: DType,
        dtype: DType,
    ) -> FireResult<()> {
        let db = d_buf.read_to_host_bytes()?;
        let lb = l_buf.read_to_host_bytes()?;
        let mut lens = Vec::with_capacity(num_segs);
        let mut offs = Vec::with_capacity(num_segs);
        let mut cur = 0usize;
        for s in 0..num_segs {
            let raw = read_i64_at(&lb, len_dtype, l_off + s)?;
            if raw < 0 {
                return Err(FireError::InvalidArgument(format!(
                    "segment_reduce_fwd: negative segment length {raw}"
                )));
            }
            let len = usize::try_from(raw).map_err(|_| {
                FireError::InvalidArgument(format!(
                    "segment_reduce_fwd: segment length {raw} overflows usize"
                ))
            })?;
            if cur.checked_add(len).is_none_or(|end| end > axis_len) {
                return Err(FireError::InvalidArgument(format!(
                    "segment_reduce_fwd: segment {s} exceeds axis_len {axis_len}"
                )));
            }
            offs.push(cur);
            lens.push(len);
            cur += len;
        }
        if cur != axis_len {
            return Err(FireError::InvalidArgument(format!(
                "segment_reduce_fwd: sum of lengths ({cur}) must equal axis_len ({axis_len})"
            )));
        }

        let total = num_segs * inner;
        let mut ob = vec![0u8; total * dtype.byte_size()];
        for s in 0..num_segs {
            let off = offs[s];
            let len = lens[s];
            for i in 0..inner {
                let gid = s * inner + i;
                if dtype.is_floating_point() {
                    let init_q = initial.map(|v| quantize_f32(v as f32, dtype));
                    let res = if len == 0 {
                        if let Some(iv) = init_q {
                            iv
                        } else {
                            match mode {
                                0 => 0.0,
                                1 => f32::NAN,
                                2 => f32::NEG_INFINITY,
                                3 => f32::INFINITY,
                                _ => 1.0,
                            }
                        }
                    } else {
                        match mode {
                            0 => {
                                let mut acc = init_q.unwrap_or(0.0);
                                for k in 0..len {
                                    acc +=
                                        read_float_at(&db, dtype, d_off + (off + k) * inner + i)?;
                                }
                                acc
                            }
                            1 => {
                                let mut acc = init_q.unwrap_or(0.0);
                                for k in 0..len {
                                    acc +=
                                        read_float_at(&db, dtype, d_off + (off + k) * inner + i)?;
                                }
                                acc / (len as f32)
                            }
                            2 => {
                                let mut acc = init_q.unwrap_or(f32::NEG_INFINITY);
                                for k in 0..len {
                                    let v =
                                        read_float_at(&db, dtype, d_off + (off + k) * inner + i)?;
                                    if acc.is_nan() || v.is_nan() {
                                        acc = f32::NAN;
                                    } else if v > acc {
                                        acc = v;
                                    }
                                }
                                acc
                            }
                            3 => {
                                let mut acc = init_q.unwrap_or(f32::INFINITY);
                                for k in 0..len {
                                    let v =
                                        read_float_at(&db, dtype, d_off + (off + k) * inner + i)?;
                                    if acc.is_nan() || v.is_nan() {
                                        acc = f32::NAN;
                                    } else if v < acc {
                                        acc = v;
                                    }
                                }
                                acc
                            }
                            _ => {
                                let mut acc = init_q.unwrap_or(1.0);
                                for k in 0..len {
                                    acc *=
                                        read_float_at(&db, dtype, d_off + (off + k) * inner + i)?;
                                }
                                acc
                            }
                        }
                    };
                    write_float_at(&mut ob, dtype, gid, res)?;
                } else {
                    let init_i = init_i64_override.or_else(|| initial.map(|v| v as i64));
                    let dmin = match dtype {
                        DType::I64 => i64::MIN,
                        DType::I32 => i64::from(i32::MIN),
                        DType::I8 => i64::from(i8::MIN),
                        _ => 0,
                    };
                    let dmax = match dtype {
                        DType::I64 => i64::MAX,
                        DType::I32 => i64::from(i32::MAX),
                        DType::I8 => i64::from(i8::MAX),
                        DType::U8 => i64::from(u8::MAX),
                        _ => 1,
                    };
                    let res = if len == 0 {
                        init_i.unwrap_or(match mode {
                            0 => 0,
                            2 => dmin,
                            3 => dmax,
                            4 => 1,
                            _ => 0,
                        })
                    } else {
                        match mode {
                            0 => {
                                let mut acc = init_i.unwrap_or(0);
                                for k in 0..len {
                                    acc = acc.wrapping_add(read_i64_at(
                                        &db,
                                        dtype,
                                        d_off + (off + k) * inner + i,
                                    )?);
                                }
                                acc
                            }
                            2 => {
                                let mut acc = init_i.unwrap_or(dmin);
                                for k in 0..len {
                                    let v = read_i64_at(&db, dtype, d_off + (off + k) * inner + i)?;
                                    if v > acc {
                                        acc = v;
                                    }
                                }
                                acc
                            }
                            3 => {
                                let mut acc = init_i.unwrap_or(dmax);
                                for k in 0..len {
                                    let v = read_i64_at(&db, dtype, d_off + (off + k) * inner + i)?;
                                    if v < acc {
                                        acc = v;
                                    }
                                }
                                acc
                            }
                            _ => {
                                let mut acc = init_i.unwrap_or(1);
                                for k in 0..len {
                                    acc = acc.wrapping_mul(read_i64_at(
                                        &db,
                                        dtype,
                                        d_off + (off + k) * inner + i,
                                    )?);
                                }
                                acc
                            }
                        }
                    };
                    write_i64_at(&mut ob, dtype, gid, res)?;
                }
            }
        }
        out_buf.write_from_host_bytes(&ob)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn sim_segment_reduce_bwd(
        g_buf: &RocmBuffer,
        o_buf: &RocmBuffer,
        d_buf: &RocmBuffer,
        l_buf: &RocmBuffer,
        gd_buf: &RocmBuffer,
        g_off: usize,
        o_off: usize,
        d_off: usize,
        l_off: usize,
        axis_len: usize,
        num_segs: usize,
        inner: usize,
        mode: u32,
        len_dtype: DType,
        dtype: DType,
    ) -> FireResult<()> {
        let gb = g_buf.read_to_host_bytes()?;
        let ob = o_buf.read_to_host_bytes()?;
        let db = d_buf.read_to_host_bytes()?;
        let lb = l_buf.read_to_host_bytes()?;
        let mut lens = Vec::with_capacity(num_segs);
        let mut offs = Vec::with_capacity(num_segs);
        let mut cur = 0usize;
        for s in 0..num_segs {
            let raw = read_i64_at(&lb, len_dtype, l_off + s)?;
            if raw < 0 {
                return Err(FireError::InvalidArgument(format!(
                    "segment_reduce_bwd: negative segment length {raw}"
                )));
            }
            let len = usize::try_from(raw).map_err(|_| {
                FireError::InvalidArgument(format!(
                    "segment_reduce_bwd: segment length {raw} overflows usize"
                ))
            })?;
            if cur.checked_add(len).is_none_or(|end| end > axis_len) {
                return Err(FireError::InvalidArgument(format!(
                    "segment_reduce_bwd: segment {s} exceeds axis_len {axis_len}"
                )));
            }
            offs.push(cur);
            lens.push(len);
            cur += len;
        }
        if cur != axis_len {
            return Err(FireError::InvalidArgument(format!(
                "segment_reduce_bwd: sum of lengths ({cur}) must equal axis_len ({axis_len})"
            )));
        }

        let mut gdb = vec![0u8; axis_len * inner * dtype.byte_size()];
        for s in 0..num_segs {
            let off = offs[s];
            let len = lens[s];
            if len == 0 {
                continue;
            }
            for i in 0..inner {
                let gid = s * inner + i;
                let g = read_float_at(&gb, dtype, g_off + gid)?;
                let ov = read_float_at(&ob, dtype, o_off + gid)?;
                match mode {
                    0 => {
                        for k in 0..len {
                            write_float_at(&mut gdb, dtype, (off + k) * inner + i, g)?;
                        }
                    }
                    1 => {
                        let gs = g / (len as f32);
                        for k in 0..len {
                            write_float_at(&mut gdb, dtype, (off + k) * inner + i, gs)?;
                        }
                    }
                    2 | 3 => {
                        let mut ties = 0usize;
                        for k in 0..len {
                            let v = read_float_at(&db, dtype, d_off + (off + k) * inner + i)?;
                            if (ov.is_nan() && v.is_nan()) || (!ov.is_nan() && v == ov) {
                                ties += 1;
                            }
                        }
                        let share = if ties > 0 { g / (ties as f32) } else { 0.0 };
                        for k in 0..len {
                            let d_pos = (off + k) * inner + i;
                            let v = read_float_at(&db, dtype, d_off + d_pos)?;
                            let m = (ov.is_nan() && v.is_nan()) || (!ov.is_nan() && v == ov);
                            write_float_at(&mut gdb, dtype, d_pos, if m { share } else { 0.0 })?;
                        }
                    }
                    _ => {
                        let mut zc = 0usize;
                        let mut nzp = 1.0f32;
                        for k in 0..len {
                            let v = read_float_at(&db, dtype, d_off + (off + k) * inner + i)?;
                            if v == 0.0 {
                                zc += 1;
                            } else {
                                nzp *= v;
                            }
                        }
                        for k in 0..len {
                            let d_pos = (off + k) * inner + i;
                            let v = read_float_at(&db, dtype, d_off + d_pos)?;
                            let prod_other = if nzp.is_finite() && nzp != 0.0 && v.is_finite() {
                                if v == 0.0 {
                                    if zc == 1 {
                                        nzp
                                    } else {
                                        0.0
                                    }
                                } else if zc > 0 {
                                    0.0
                                } else {
                                    nzp / v
                                }
                            } else {
                                let mut p = 1.0f32;
                                for j in 0..len {
                                    if j != k {
                                        p *= read_float_at(
                                            &db,
                                            dtype,
                                            d_off + (off + j) * inner + i,
                                        )?;
                                    }
                                }
                                p
                            };
                            write_float_at(&mut gdb, dtype, d_pos, g * prod_other)?;
                        }
                    }
                }
            }
        }
        gd_buf.write_from_host_bytes(&gdb)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn sim_order_stats(
        x_buf: &RocmBuffer,
        ov_buf: &RocmBuffer,
        oi_buf: &RocmBuffer,
        x_off: usize,
        outer: usize,
        axis_len: usize,
        inner: usize,
        mode: u32,
        param: f32,
        dtype: DType,
    ) -> FireResult<()> {
        let xb = x_buf.read_to_host_bytes()?;
        let slices = outer * inner;
        let mut ovb = vec![0u8; slices * dtype.byte_size()];
        let mut oib = vec![0u8; slices * 8];
        for sid in 0..slices {
            let o = sid / inner;
            let i = sid % inner;
            if dtype.is_floating_point() {
                let mut pairs: Vec<(f32, usize)> = Vec::with_capacity(axis_len);
                let mut first_nan: Option<usize> = None;
                for k in 0..axis_len {
                    let pos = x_off + (o * axis_len + k) * inner + i;
                    let v = read_float_at(&xb, dtype, pos)?;
                    if v.is_nan() && first_nan.is_none() {
                        first_nan = Some(k);
                    }
                    pairs.push((v, k));
                }
                let cmp_f32 = |a: &(f32, usize), b: &(f32, usize)| -> Ordering {
                    match (a.0.is_nan(), b.0.is_nan()) {
                        (true, true) => a.1.cmp(&b.1),
                        (true, false) => Ordering::Greater,
                        (false, true) => Ordering::Less,
                        (false, false) => {
                            a.0.partial_cmp(&b.0)
                                .unwrap_or(Ordering::Equal)
                                .then_with(|| a.1.cmp(&b.1))
                        }
                    }
                };
                let (val, idx): (f32, i64) = match mode {
                    0 => {
                        if let Some(nk) = first_nan {
                            (f32::NAN, nk as i64)
                        } else {
                            pairs.sort_by(cmp_f32);
                            let mid = (pairs.len() - 1) / 2;
                            (pairs[mid].0, pairs[mid].1 as i64)
                        }
                    }
                    4 => {
                        let mut valid: Vec<(f32, usize)> =
                            pairs.into_iter().filter(|p| !p.0.is_nan()).collect();
                        if valid.is_empty() {
                            (f32::NAN, 0)
                        } else {
                            valid.sort_by(cmp_f32);
                            let mid = (valid.len() - 1) / 2;
                            (valid[mid].0, valid[mid].1 as i64)
                        }
                    }
                    1 | 5 => {
                        if mode == 1 && first_nan.is_some() {
                            (f32::NAN, 0)
                        } else {
                            let mut valid: Vec<(f32, usize)> =
                                pairs.into_iter().filter(|p| !p.0.is_nan()).collect();
                            if valid.is_empty() {
                                (f32::NAN, 0)
                            } else {
                                valid.sort_by(cmp_f32);
                                let pos_f = param * ((valid.len() - 1) as f32);
                                let lo = (pos_f.floor() as usize).min(valid.len() - 1);
                                let hi = (pos_f.ceil() as usize).min(valid.len() - 1);
                                let frac = pos_f - (lo as f32);
                                let vlo = valid[lo].0;
                                let vhi = valid[hi].0;
                                let res = if lo == hi || frac == 0.0 || vlo == vhi {
                                    vlo
                                } else if frac == 1.0 {
                                    vhi
                                } else {
                                    let diff = vhi - vlo;
                                    if diff.is_infinite() {
                                        (1.0 - frac) * vlo + frac * vhi
                                    } else {
                                        vlo + frac * diff
                                    }
                                };
                                (res, valid[lo].1 as i64)
                            }
                        }
                    }
                    2 => {
                        pairs.sort_by(cmp_f32);
                        let target = ((param as usize).saturating_sub(1)).min(axis_len - 1);
                        (pairs[target].0, pairs[target].1 as i64)
                    }
                    _ => {
                        pairs.sort_by(cmp_f32);
                        let mut best_cnt = 0usize;
                        let mut best_val = pairs[0].0;
                        let mut best_idx = pairs[0].1;
                        let mut p = 0usize;
                        while p < pairs.len() {
                            let cv = pairs[p].0;
                            let mut last_i = pairs[p].1;
                            let mut cnt = 1usize;
                            if !cv.is_nan() {
                                while p + cnt < pairs.len() && pairs[p + cnt].0 == cv {
                                    last_i = pairs[p + cnt].1;
                                    cnt += 1;
                                }
                            }
                            if cnt > best_cnt {
                                best_cnt = cnt;
                                best_val = cv;
                                best_idx = last_i;
                            }
                            p += cnt;
                        }
                        (best_val, best_idx as i64)
                    }
                };
                write_float_at(&mut ovb, dtype, sid, val)?;
                oib[sid * 8..sid * 8 + 8].copy_from_slice(&idx.to_le_bytes());
            } else {
                let mut pairs: Vec<(i64, usize)> = Vec::with_capacity(axis_len);
                for k in 0..axis_len {
                    let pos = x_off + (o * axis_len + k) * inner + i;
                    pairs.push((read_i64_at(&xb, dtype, pos)?, k));
                }
                pairs.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                let (val, idx): (i64, i64) = match mode {
                    0 | 4 => {
                        let mid = (pairs.len() - 1) / 2;
                        (pairs[mid].0, pairs[mid].1 as i64)
                    }
                    2 => {
                        let target = ((param as usize).saturating_sub(1)).min(axis_len - 1);
                        (pairs[target].0, pairs[target].1 as i64)
                    }
                    _ => {
                        let mut best_cnt = 0usize;
                        let mut best_val = pairs[0].0;
                        let mut best_idx = pairs[0].1;
                        let mut p = 0usize;
                        while p < pairs.len() {
                            let cv = pairs[p].0;
                            let mut last_i = pairs[p].1;
                            let mut cnt = 1usize;
                            while p + cnt < pairs.len() && pairs[p + cnt].0 == cv {
                                last_i = pairs[p + cnt].1;
                                cnt += 1;
                            }
                            if cnt > best_cnt {
                                best_cnt = cnt;
                                best_val = cv;
                                best_idx = last_i;
                            }
                            p += cnt;
                        }
                        (best_val, best_idx as i64)
                    }
                };
                write_i64_at(&mut ovb, dtype, sid, val)?;
                oib[sid * 8..sid * 8 + 8].copy_from_slice(&idx.to_le_bytes());
            }
        }
        ov_buf.write_from_host_bytes(&ovb)?;
        oi_buf.write_from_host_bytes(&oib)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn sim_conv3d_fwd(
        x_buf: &RocmBuffer,
        w_buf: &RocmBuffer,
        bias: Option<(&RocmBuffer, usize)>,
        out_buf: &RocmBuffer,
        x_off: usize,
        w_off: usize,
        x_d: &[usize],
        w_d: &[usize],
        o_d: &[usize],
        stride: [usize; 3],
        padding: [usize; 3],
        dilation: [usize; 3],
        groups: usize,
        dtype: DType,
    ) -> FireResult<()> {
        let xb = x_buf.read_to_host_bytes()?;
        let wb = w_buf.read_to_host_bytes()?;
        let bb = match bias {
            Some((b, bo)) => Some((b.read_to_host_bytes()?, bo)),
            None => None,
        };
        let (n, c_in, d_in, h_in, w_in) = (x_d[0], x_d[1], x_d[2], x_d[3], x_d[4]);
        let (c_out, c_in_g, k_d, k_h, k_w) = (w_d[0], w_d[1], w_d[2], w_d[3], w_d[4]);
        let (d_out, h_out, w_out) = (o_d[2], o_d[3], o_d[4]);
        let c_out_g = c_out / groups;
        let total = n * c_out * d_out * h_out * w_out;
        let mut ob = vec![0u8; total * dtype.byte_size()];

        for idx in 0..total {
            let ow = idx % w_out;
            let mut t = idx / w_out;
            let oh = t % h_out;
            t /= h_out;
            let od = t % d_out;
            t /= d_out;
            let oc = t % c_out;
            let ni = t / c_out;
            let g = oc / c_out_g;
            let ic_start = g * c_in_g;

            let mut acc = match &bb {
                Some((b_bytes, b_off)) => read_float_at(b_bytes, dtype, b_off + oc)?,
                None => 0.0,
            };
            for icl in 0..c_in_g {
                let ic = ic_start + icl;
                for kd in 0..k_d {
                    let id = (od * stride[0] + kd * dilation[0]) as isize - padding[0] as isize;
                    if id < 0 || id >= d_in as isize {
                        continue;
                    }
                    for kh in 0..k_h {
                        let ih = (oh * stride[1] + kh * dilation[1]) as isize - padding[1] as isize;
                        if ih < 0 || ih >= h_in as isize {
                            continue;
                        }
                        for kw in 0..k_w {
                            let iw =
                                (ow * stride[2] + kw * dilation[2]) as isize - padding[2] as isize;
                            if iw >= 0 && iw < w_in as isize {
                                let xp = x_off
                                    + ((((ni * c_in + ic) * d_in + id as usize) * h_in
                                        + ih as usize)
                                        * w_in
                                        + iw as usize);
                                let wp = w_off
                                    + ((((oc * c_in_g + icl) * k_d + kd) * k_h + kh) * k_w + kw);
                                acc +=
                                    read_float_at(&xb, dtype, xp)? * read_float_at(&wb, dtype, wp)?;
                            }
                        }
                    }
                }
            }
            write_float_at(&mut ob, dtype, idx, acc)?;
        }
        out_buf.write_from_host_bytes(&ob)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn sim_conv_transpose2d_fwd(
        x_buf: &RocmBuffer,
        w_buf: &RocmBuffer,
        bias: Option<(&RocmBuffer, usize)>,
        out_buf: &RocmBuffer,
        x_off: usize,
        w_off: usize,
        x_d: &[usize],
        w_d: &[usize],
        o_d: &[usize],
        stride: [usize; 2],
        padding: [usize; 2],
        dilation: [usize; 2],
        groups: usize,
        dtype: DType,
    ) -> FireResult<()> {
        let xb = x_buf.read_to_host_bytes()?;
        let wb = w_buf.read_to_host_bytes()?;
        let bb = match bias {
            Some((b, bo)) => Some((b.read_to_host_bytes()?, bo)),
            None => None,
        };
        let (n, c_in, h_in, w_in) = (x_d[0], x_d[1], x_d[2], x_d[3]);
        let (c_out_g, k_h, k_w) = (w_d[1], w_d[2], w_d[3]);
        let (c_out, h_out, w_out) = (o_d[1], o_d[2], o_d[3]);
        let c_in_g = c_in / groups;
        let total = n * c_out * h_out * w_out;
        let mut ob = vec![0u8; total * dtype.byte_size()];

        for idx in 0..total {
            let ow = idx % w_out;
            let mut t = idx / w_out;
            let oh = t % h_out;
            t /= h_out;
            let oc = t % c_out;
            let ni = t / c_out;
            let g = oc / c_out_g;
            let ocl = oc % c_out_g;
            let ic_start = g * c_in_g;

            let mut acc = match &bb {
                Some((b_bytes, b_off)) => read_float_at(b_bytes, dtype, b_off + oc)?,
                None => 0.0,
            };
            for icl in 0..c_in_g {
                let ic = ic_start + icl;
                for kh in 0..k_h {
                    let nh = oh as isize + padding[0] as isize - (kh * dilation[0]) as isize;
                    if nh < 0 || nh % (stride[0] as isize) != 0 {
                        continue;
                    }
                    let ih = (nh / (stride[0] as isize)) as usize;
                    if ih >= h_in {
                        continue;
                    }
                    for kw in 0..k_w {
                        let nw = ow as isize + padding[1] as isize - (kw * dilation[1]) as isize;
                        if nw >= 0 && nw % (stride[1] as isize) == 0 {
                            let iw = (nw / (stride[1] as isize)) as usize;
                            if iw < w_in {
                                let xp = x_off + (((ni * c_in + ic) * h_in + ih) * w_in + iw);
                                let wp = w_off + (((ic * c_out_g + ocl) * k_h + kh) * k_w + kw);
                                acc +=
                                    read_float_at(&xb, dtype, xp)? * read_float_at(&wb, dtype, wp)?;
                            }
                        }
                    }
                }
            }
            write_float_at(&mut ob, dtype, idx, acc)?;
        }
        out_buf.write_from_host_bytes(&ob)
    }

    #[inline]
    fn gs_unnorm_grad(coord: f32, size: usize, align_corners: bool) -> (f32, f32) {
        if align_corners {
            let s = (size.saturating_sub(1)) as f32;
            (((coord + 1.0) * 0.5) * s, s * 0.5)
        } else {
            let s = size as f32;
            (((coord + 1.0) * s - 1.0) * 0.5, s * 0.5)
        }
    }

    #[inline]
    fn gs_clip_grad(val: f32, size: usize) -> (f32, f32) {
        if val <= 0.0 {
            return (0.0, 0.0);
        }
        let max_v = size.saturating_sub(1) as f32;
        if val >= max_v {
            return (max_v, 0.0);
        }
        if !val.is_finite() {
            return (val, 0.0);
        }
        (val, 1.0)
    }

    #[inline]
    fn gs_reflect_grad(val: f32, twice_low: i64, twice_high: i64) -> (f32, f32) {
        if twice_low == twice_high {
            return (0.0, 0.0);
        }
        let min_v = (twice_low as f32) * 0.5;
        let span = ((twice_high - twice_low) as f32) * 0.5;
        let mut v = val - min_v;
        let mut gm = 1.0f32;
        if v < 0.0 {
            gm = -1.0;
            v = -v;
        }
        let extra = v % span;
        let odd = ((v / span).floor() % 2.0) != 0.0;
        if !odd {
            (extra + min_v, gm)
        } else {
            (span - extra + min_v, -gm)
        }
    }

    #[inline]
    fn gs_source_index(coord: f32, size: usize, pad_mode: u32, align_corners: bool) -> (f32, f32) {
        let (mut c, mut g) = gs_unnorm_grad(coord, size, align_corners);
        if pad_mode == 1 {
            let (cc, gc) = gs_clip_grad(c, size);
            c = cc;
            g *= gc;
        } else if pad_mode == 2 {
            let tl = if align_corners { 0 } else { -1 };
            let th = if align_corners {
                2 * (size as i64 - 1)
            } else {
                2 * size as i64 - 1
            };
            let (rc, gr) = gs_reflect_grad(c, tl, th);
            let (cc, gc) = gs_clip_grad(rc, size);
            c = cc;
            g *= gr * gc;
        }
        (c, g)
    }

    #[inline]
    fn gs_compute_coords(coord: f32, size: usize, pad_mode: u32, align_corners: bool) -> f32 {
        if pad_mode == 1 {
            gs_clip_grad(coord, size).0
        } else if pad_mode == 2 {
            let tl = if align_corners { 0 } else { -1 };
            let th = if align_corners {
                2 * (size as i64 - 1)
            } else {
                2 * size as i64 - 1
            };
            let r = gs_reflect_grad(coord, tl, th).0;
            gs_clip_grad(r, size).0
        } else {
            coord
        }
    }

    #[inline]
    fn gs_safe_floor(v: f32, size: usize) -> isize {
        if v.is_finite() && v >= -2.0 && v <= (size as f32) + 1.0 {
            v.floor() as isize
        } else {
            -10
        }
    }

    #[inline]
    fn gs_safe_nearest(v: f32, size: usize) -> isize {
        if v.is_finite() && v >= -1.0 && v <= size as f32 {
            v.round_ties_even() as isize
        } else {
            -10
        }
    }

    #[inline]
    fn gs_cubic_coeffs(t: f32) -> [f32; 4] {
        const A: f32 = -0.75;
        let c1 = |x: f32| ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
        let c2 = |x: f32| ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A;
        [c2(t + 1.0), c1(t), c1(1.0 - t), c2(2.0 - t)]
    }

    #[inline]
    fn gs_cubic_coeffs_grad(t: f32) -> [f32; 4] {
        const A: f32 = -0.75;
        let x0 = -1.0 - t;
        let x1 = -t;
        let x2 = 1.0 - t;
        let x3 = 2.0 - t;
        [
            (-3.0 * A * x0 - 10.0 * A) * x0 - 8.0 * A,
            (-3.0 * (A + 2.0) * x1 - 2.0 * (A + 3.0)) * x1,
            (3.0 * (A + 2.0) * x2 - 2.0 * (A + 3.0)) * x2,
            (3.0 * A * x3 - 10.0 * A) * x3 + 8.0 * A,
        ]
    }

    #[inline]
    fn gs_resolve_cubic_tap(tap: f32, size: usize, pad_mode: u32, align_corners: bool) -> isize {
        let mapped = gs_compute_coords(tap, size, pad_mode, align_corners);
        if mapped.is_finite() && mapped >= 0.0 && mapped < size as f32 {
            let idx = mapped as isize;
            if idx < size as isize {
                idx
            } else {
                -1
            }
        } else {
            -1
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn sim_grid_sample_fwd(
        inp_buf: &RocmBuffer,
        grid_buf: &RocmBuffer,
        out_buf: &RocmBuffer,
        inp_off: usize,
        grid_off: usize,
        batch: usize,
        channels: usize,
        d_in: usize,
        h_in: usize,
        w_in: usize,
        d_out: usize,
        h_out: usize,
        w_out: usize,
        is_5d: bool,
        mode: u32,
        pad_mode: u32,
        align_corners: bool,
        dtype: DType,
    ) -> FireResult<()> {
        let ib = inp_buf.read_to_host_bytes()?;
        let gb = grid_buf.read_to_host_bytes()?;
        let out_spatial = if is_5d {
            d_out * h_out * w_out
        } else {
            h_out * w_out
        };
        let total = batch * channels * out_spatial;
        let mut ob = vec![0u8; total * dtype.byte_size()];

        for gid in 0..total {
            let spatial = gid % out_spatial;
            let tmp = gid / out_spatial;
            let c = tmp % channels;
            let n = tmp / channels;
            let mut res = 0.0f32;
            if !is_5d {
                let g_idx = grid_off + (n * out_spatial + spatial) * 2;
                let x = read_float_at(&gb, dtype, g_idx)?;
                let y = read_float_at(&gb, dtype, g_idx + 1)?;
                let in_base = inp_off + (n * channels + c) * (h_in * w_in);
                if mode == 0 {
                    let ix = gs_source_index(x, w_in, pad_mode, align_corners).0;
                    let iy = gs_source_index(y, h_in, pad_mode, align_corners).0;
                    let ix0 = gs_safe_floor(ix, w_in);
                    let iy0 = gs_safe_floor(iy, h_in);
                    let ix1 = ix0 + 1;
                    let iy1 = iy0 + 1;
                    let corners = [
                        (iy0, ix0, ((ix1 as f32) - ix) * ((iy1 as f32) - iy)),
                        (iy0, ix1, (ix - (ix0 as f32)) * ((iy1 as f32) - iy)),
                        (iy1, ix0, ((ix1 as f32) - ix) * (iy - (iy0 as f32))),
                        (iy1, ix1, (ix - (ix0 as f32)) * (iy - (iy0 as f32))),
                    ];
                    for (cy, cx, wt) in corners {
                        if cy >= 0 && cy < h_in as isize && cx >= 0 && cx < w_in as isize {
                            res += read_float_at(
                                &ib,
                                dtype,
                                in_base + (cy as usize) * w_in + (cx as usize),
                            )? * wt;
                        }
                    }
                } else if mode == 1 {
                    let ix = gs_source_index(x, w_in, pad_mode, align_corners).0;
                    let iy = gs_source_index(y, h_in, pad_mode, align_corners).0;
                    let rx = gs_safe_nearest(ix, w_in);
                    let ry = gs_safe_nearest(iy, h_in);
                    if ry >= 0 && ry < h_in as isize && rx >= 0 && rx < w_in as isize {
                        res = read_float_at(
                            &ib,
                            dtype,
                            in_base + (ry as usize) * w_in + (rx as usize),
                        )?;
                    }
                } else {
                    let ix = gs_unnorm_grad(x, w_in, align_corners).0;
                    let iy = gs_unnorm_grad(y, h_in, align_corners).0;
                    let ix_nw = ix.floor();
                    let iy_nw = iy.floor();
                    let xc = gs_cubic_coeffs(ix - ix_nw);
                    let yc = gs_cubic_coeffs(iy - iy_nw);
                    for (j, &yc_j) in yc.iter().enumerate() {
                        let ty = gs_resolve_cubic_tap(
                            iy_nw - 1.0 + j as f32,
                            h_in,
                            pad_mode,
                            align_corners,
                        );
                        if ty < 0 {
                            continue;
                        }
                        for (i, &xc_i) in xc.iter().enumerate() {
                            let tx = gs_resolve_cubic_tap(
                                ix_nw - 1.0 + i as f32,
                                w_in,
                                pad_mode,
                                align_corners,
                            );
                            if tx >= 0 {
                                res += read_float_at(
                                    &ib,
                                    dtype,
                                    in_base + (ty as usize) * w_in + (tx as usize),
                                )? * xc_i
                                    * yc_j;
                            }
                        }
                    }
                }
            } else {
                let g_idx = grid_off + (n * out_spatial + spatial) * 3;
                let x = read_float_at(&gb, dtype, g_idx)?;
                let y = read_float_at(&gb, dtype, g_idx + 1)?;
                let z = read_float_at(&gb, dtype, g_idx + 2)?;
                let ix = gs_source_index(x, w_in, pad_mode, align_corners).0;
                let iy = gs_source_index(y, h_in, pad_mode, align_corners).0;
                let iz = gs_source_index(z, d_in, pad_mode, align_corners).0;
                let in_hw = h_in * w_in;
                let in_base = inp_off + (n * channels + c) * (d_in * in_hw);
                if mode == 0 {
                    let ix0 = gs_safe_floor(ix, w_in);
                    let iy0 = gs_safe_floor(iy, h_in);
                    let iz0 = gs_safe_floor(iz, d_in);
                    let ds = [iz0, iz0 + 1];
                    let hs = [iy0, iy0 + 1];
                    let ws = [ix0, ix0 + 1];
                    let wds = [(iz0 + 1) as f32 - iz, iz - iz0 as f32];
                    let whs = [(iy0 + 1) as f32 - iy, iy - iy0 as f32];
                    let wws = [(ix0 + 1) as f32 - ix, ix - ix0 as f32];
                    for a in 0..2 {
                        if ds[a] < 0 || ds[a] >= d_in as isize {
                            continue;
                        }
                        for b in 0..2 {
                            if hs[b] < 0 || hs[b] >= h_in as isize {
                                continue;
                            }
                            for k in 0..2 {
                                if ws[k] >= 0 && ws[k] < w_in as isize {
                                    let pos = in_base
                                        + (ds[a] as usize) * in_hw
                                        + (hs[b] as usize) * w_in
                                        + (ws[k] as usize);
                                    res += read_float_at(&ib, dtype, pos)?
                                        * (wds[a] * whs[b] * wws[k]);
                                }
                            }
                        }
                    }
                } else {
                    let rx = gs_safe_nearest(ix, w_in);
                    let ry = gs_safe_nearest(iy, h_in);
                    let rz = gs_safe_nearest(iz, d_in);
                    if rz >= 0
                        && rz < d_in as isize
                        && ry >= 0
                        && ry < h_in as isize
                        && rx >= 0
                        && rx < w_in as isize
                    {
                        let pos =
                            in_base + (rz as usize) * in_hw + (ry as usize) * w_in + (rx as usize);
                        res = read_float_at(&ib, dtype, pos)?;
                    }
                }
            }
            write_float_at(&mut ob, dtype, gid, res)?;
        }
        out_buf.write_from_host_bytes(&ob)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn sim_grid_sample_bwd(
        go_buf: &RocmBuffer,
        inp_buf: &RocmBuffer,
        grid_buf: &RocmBuffer,
        grad_in_buf: &RocmBuffer,
        grad_grid_buf: &RocmBuffer,
        go_off: usize,
        inp_off: usize,
        grid_off: usize,
        batch: usize,
        channels: usize,
        d_in: usize,
        h_in: usize,
        w_in: usize,
        d_out: usize,
        h_out: usize,
        w_out: usize,
        is_5d: bool,
        mode: u32,
        pad_mode: u32,
        align_corners: bool,
        dtype: DType,
    ) -> FireResult<()> {
        let gob = go_buf.read_to_host_bytes()?;
        let ib = inp_buf.read_to_host_bytes()?;
        let gb = grid_buf.read_to_host_bytes()?;
        let in_spatial = if is_5d {
            d_in * h_in * w_in
        } else {
            h_in * w_in
        };
        let out_spatial = if is_5d {
            d_out * h_out * w_out
        } else {
            h_out * w_out
        };
        let mut gi_acc = vec![0.0f32; batch * channels * in_spatial];
        let comps = if is_5d { 3 } else { 2 };
        let mut gg_bytes = vec![0u8; batch * out_spatial * comps * dtype.byte_size()];

        for gid in 0..(batch * out_spatial) {
            let spatial = gid % out_spatial;
            let n = gid / out_spatial;
            if !is_5d {
                let x = read_float_at(&gb, dtype, grid_off + gid * 2)?;
                let y = read_float_at(&gb, dtype, grid_off + gid * 2 + 1)?;
                let in_hw = h_in * w_in;
                if mode == 0 {
                    let (ix, gix_m) = gs_source_index(x, w_in, pad_mode, align_corners);
                    let (iy, giy_m) = gs_source_index(y, h_in, pad_mode, align_corners);
                    let ix0 = gs_safe_floor(ix, w_in);
                    let iy0 = gs_safe_floor(iy, h_in);
                    let ix1 = ix0 + 1;
                    let iy1 = iy0 + 1;
                    let nw = ((ix1 as f32) - ix) * ((iy1 as f32) - iy);
                    let ne = (ix - (ix0 as f32)) * ((iy1 as f32) - iy);
                    let sw = ((ix1 as f32) - ix) * (iy - (iy0 as f32));
                    let se = (ix - (ix0 as f32)) * (iy - (iy0 as f32));
                    let mut gix = 0.0f32;
                    let mut giy = 0.0f32;
                    for c in 0..channels {
                        let go = read_float_at(
                            &gob,
                            dtype,
                            go_off + (n * channels + c) * out_spatial + spatial,
                        )?;
                        let gi_base = (n * channels + c) * in_hw;
                        let in_base = inp_off + gi_base;
                        if iy0 >= 0 && iy0 < h_in as isize && ix0 >= 0 && ix0 < w_in as isize {
                            let rel = (iy0 as usize) * w_in + (ix0 as usize);
                            gi_acc[gi_base + rel] += nw * go;
                            let v = read_float_at(&ib, dtype, in_base + rel)?;
                            gix -= v * ((iy1 as f32) - iy) * go;
                            giy -= v * ((ix1 as f32) - ix) * go;
                        }
                        if iy0 >= 0 && iy0 < h_in as isize && ix1 >= 0 && ix1 < w_in as isize {
                            let rel = (iy0 as usize) * w_in + (ix1 as usize);
                            gi_acc[gi_base + rel] += ne * go;
                            let v = read_float_at(&ib, dtype, in_base + rel)?;
                            gix += v * ((iy1 as f32) - iy) * go;
                            giy -= v * (ix - (ix0 as f32)) * go;
                        }
                        if iy1 >= 0 && iy1 < h_in as isize && ix0 >= 0 && ix0 < w_in as isize {
                            let rel = (iy1 as usize) * w_in + (ix0 as usize);
                            gi_acc[gi_base + rel] += sw * go;
                            let v = read_float_at(&ib, dtype, in_base + rel)?;
                            gix -= v * (iy - (iy0 as f32)) * go;
                            giy += v * ((ix1 as f32) - ix) * go;
                        }
                        if iy1 >= 0 && iy1 < h_in as isize && ix1 >= 0 && ix1 < w_in as isize {
                            let rel = (iy1 as usize) * w_in + (ix1 as usize);
                            gi_acc[gi_base + rel] += se * go;
                            let v = read_float_at(&ib, dtype, in_base + rel)?;
                            gix += v * (iy - (iy0 as f32)) * go;
                            giy += v * (ix - (ix0 as f32)) * go;
                        }
                    }
                    write_float_at(&mut gg_bytes, dtype, gid * 2, gix_m * gix)?;
                    write_float_at(&mut gg_bytes, dtype, gid * 2 + 1, giy_m * giy)?;
                } else if mode == 1 {
                    let ix = gs_source_index(x, w_in, pad_mode, align_corners).0;
                    let iy = gs_source_index(y, h_in, pad_mode, align_corners).0;
                    let rx = gs_safe_nearest(ix, w_in);
                    let ry = gs_safe_nearest(iy, h_in);
                    if ry >= 0 && ry < h_in as isize && rx >= 0 && rx < w_in as isize {
                        let rel = (ry as usize) * w_in + (rx as usize);
                        for c in 0..channels {
                            let go = read_float_at(
                                &gob,
                                dtype,
                                go_off + (n * channels + c) * out_spatial + spatial,
                            )?;
                            gi_acc[(n * channels + c) * in_hw + rel] += go;
                        }
                    }
                    write_float_at(&mut gg_bytes, dtype, gid * 2, 0.0)?;
                    write_float_at(&mut gg_bytes, dtype, gid * 2 + 1, 0.0)?;
                } else {
                    let (ix, gix_m) = gs_unnorm_grad(x, w_in, align_corners);
                    let (iy, giy_m) = gs_unnorm_grad(y, h_in, align_corners);
                    let ix_nw = ix.floor();
                    let iy_nw = iy.floor();
                    let xc = gs_cubic_coeffs(ix - ix_nw);
                    let yc = gs_cubic_coeffs(iy - iy_nw);
                    let xcg = gs_cubic_coeffs_grad(ix - ix_nw);
                    let ycg = gs_cubic_coeffs_grad(iy - iy_nw);
                    let mut xt = [0isize; 4];
                    let mut yt = [0isize; 4];
                    for k in 0..4 {
                        xt[k] = gs_resolve_cubic_tap(
                            ix_nw - 1.0 + k as f32,
                            w_in,
                            pad_mode,
                            align_corners,
                        );
                        yt[k] = gs_resolve_cubic_tap(
                            iy_nw - 1.0 + k as f32,
                            h_in,
                            pad_mode,
                            align_corners,
                        );
                    }
                    let mut gix = 0.0f32;
                    let mut giy = 0.0f32;
                    for c in 0..channels {
                        let go = read_float_at(
                            &gob,
                            dtype,
                            go_off + (n * channels + c) * out_spatial + spatial,
                        )?;
                        let gi_base = (n * channels + c) * in_hw;
                        let in_base = inp_off + gi_base;
                        for j in 0..4 {
                            if yt[j] < 0 {
                                continue;
                            }
                            for i in 0..4 {
                                if xt[i] < 0 {
                                    continue;
                                }
                                let rel = (yt[j] as usize) * w_in + (xt[i] as usize);
                                gi_acc[gi_base + rel] += go * xc[i] * yc[j];
                                let val = read_float_at(&ib, dtype, in_base + rel)?;
                                gix -= val * xcg[i] * yc[j] * go;
                                giy -= val * ycg[j] * xc[i] * go;
                            }
                        }
                    }
                    write_float_at(&mut gg_bytes, dtype, gid * 2, gix_m * gix)?;
                    write_float_at(&mut gg_bytes, dtype, gid * 2 + 1, giy_m * giy)?;
                }
            } else {
                let x = read_float_at(&gb, dtype, grid_off + gid * 3)?;
                let y = read_float_at(&gb, dtype, grid_off + gid * 3 + 1)?;
                let z = read_float_at(&gb, dtype, grid_off + gid * 3 + 2)?;
                let (ix, gix_m) = gs_source_index(x, w_in, pad_mode, align_corners);
                let (iy, giy_m) = gs_source_index(y, h_in, pad_mode, align_corners);
                let (iz, giz_m) = gs_source_index(z, d_in, pad_mode, align_corners);
                let in_hw = h_in * w_in;
                let in_dhw = d_in * in_hw;
                if mode == 0 {
                    let ix0 = gs_safe_floor(ix, w_in);
                    let iy0 = gs_safe_floor(iy, h_in);
                    let iz0 = gs_safe_floor(iz, d_in);
                    let ds = [iz0, iz0 + 1];
                    let hs = [iy0, iy0 + 1];
                    let ws = [ix0, ix0 + 1];
                    let wds = [(iz0 + 1) as f32 - iz, iz - iz0 as f32];
                    let whs = [(iy0 + 1) as f32 - iy, iy - iy0 as f32];
                    let wws = [(ix0 + 1) as f32 - ix, ix - ix0 as f32];
                    let sgn = [-1.0f32, 1.0f32];
                    let mut gix = 0.0f32;
                    let mut giy = 0.0f32;
                    let mut giz = 0.0f32;
                    for c in 0..channels {
                        let go = read_float_at(
                            &gob,
                            dtype,
                            go_off + (n * channels + c) * out_spatial + spatial,
                        )?;
                        let gi_base = (n * channels + c) * in_dhw;
                        let in_base = inp_off + gi_base;
                        for a in 0..2 {
                            if ds[a] < 0 || ds[a] >= d_in as isize {
                                continue;
                            }
                            for b in 0..2 {
                                if hs[b] < 0 || hs[b] >= h_in as isize {
                                    continue;
                                }
                                for k in 0..2 {
                                    if ws[k] >= 0 && ws[k] < w_in as isize {
                                        let rel = (ds[a] as usize) * in_hw
                                            + (hs[b] as usize) * w_in
                                            + (ws[k] as usize);
                                        gi_acc[gi_base + rel] += wds[a] * whs[b] * wws[k] * go;
                                        let v = read_float_at(&ib, dtype, in_base + rel)?;
                                        gix += v * (sgn[k] * whs[b] * wds[a]) * go;
                                        giy += v * (wws[k] * sgn[b] * wds[a]) * go;
                                        giz += v * (wws[k] * whs[b] * sgn[a]) * go;
                                    }
                                }
                            }
                        }
                    }
                    write_float_at(&mut gg_bytes, dtype, gid * 3, gix_m * gix)?;
                    write_float_at(&mut gg_bytes, dtype, gid * 3 + 1, giy_m * giy)?;
                    write_float_at(&mut gg_bytes, dtype, gid * 3 + 2, giz_m * giz)?;
                } else {
                    let rx = gs_safe_nearest(ix, w_in);
                    let ry = gs_safe_nearest(iy, h_in);
                    let rz = gs_safe_nearest(iz, d_in);
                    if rz >= 0
                        && rz < d_in as isize
                        && ry >= 0
                        && ry < h_in as isize
                        && rx >= 0
                        && rx < w_in as isize
                    {
                        let rel = (rz as usize) * in_hw + (ry as usize) * w_in + (rx as usize);
                        for c in 0..channels {
                            let go = read_float_at(
                                &gob,
                                dtype,
                                go_off + (n * channels + c) * out_spatial + spatial,
                            )?;
                            gi_acc[(n * channels + c) * in_dhw + rel] += go;
                        }
                    }
                    write_float_at(&mut gg_bytes, dtype, gid * 3, 0.0)?;
                    write_float_at(&mut gg_bytes, dtype, gid * 3 + 1, 0.0)?;
                    write_float_at(&mut gg_bytes, dtype, gid * 3 + 2, 0.0)?;
                }
            }
        }

        let mut gi_bytes = vec![0u8; gi_acc.len() * dtype.byte_size()];
        for (idx, &v) in gi_acc.iter().enumerate() {
            write_float_at(&mut gi_bytes, dtype, idx, v)?;
        }
        grad_in_buf.write_from_host_bytes(&gi_bytes)?;
        grad_grid_buf.write_from_host_bytes(&gg_bytes)
    }

    #[inline]
    fn ag_base_coord(idx: usize, len: usize, align_corners: bool) -> f32 {
        if len <= 1 {
            return 0.0;
        }
        let step = 2.0 / ((len - 1) as f32);
        let lin = if idx < len / 2 {
            -1.0 + (idx as f32) * step
        } else {
            1.0 - ((len - 1 - idx) as f32) * step
        };
        if align_corners {
            lin
        } else {
            (lin * ((len - 1) as f32)) / (len as f32)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn sim_affine_grid(
        th_buf: &RocmBuffer,
        out_buf: &RocmBuffer,
        th_off: usize,
        batch: usize,
        depth: usize,
        height: usize,
        width: usize,
        is_5d: bool,
        align_corners: bool,
        dtype: DType,
    ) -> FireResult<()> {
        let tb = th_buf.read_to_host_bytes()?;
        let total = if is_5d {
            batch * depth * height * width
        } else {
            batch * height * width
        };
        let comps = if is_5d { 3 } else { 2 };
        let mut ob = vec![0u8; total * comps * dtype.byte_size()];
        for gid in 0..total {
            if !is_5d {
                let w = gid % width;
                let tmp = gid / width;
                let h = tmp % height;
                let n = tmp / height;
                let xw = ag_base_coord(w, width, align_corners);
                let yh = ag_base_coord(h, height, align_corners);
                let b = th_off + n * 6;
                let t00 = read_float_at(&tb, dtype, b)?;
                let t01 = read_float_at(&tb, dtype, b + 1)?;
                let t02 = read_float_at(&tb, dtype, b + 2)?;
                let t10 = read_float_at(&tb, dtype, b + 3)?;
                let t11 = read_float_at(&tb, dtype, b + 4)?;
                let t12 = read_float_at(&tb, dtype, b + 5)?;
                write_float_at(&mut ob, dtype, gid * 2, t00 * xw + t01 * yh + t02)?;
                write_float_at(&mut ob, dtype, gid * 2 + 1, t10 * xw + t11 * yh + t12)?;
            } else {
                let w = gid % width;
                let mut tmp = gid / width;
                let h = tmp % height;
                tmp /= height;
                let d = tmp % depth;
                let n = tmp / depth;
                let xw = ag_base_coord(w, width, align_corners);
                let yh = ag_base_coord(h, height, align_corners);
                let zd = ag_base_coord(d, depth, align_corners);
                let b = th_off + n * 12;
                for r in 0..3 {
                    let rb = b + r * 4;
                    let v = read_float_at(&tb, dtype, rb)? * xw
                        + read_float_at(&tb, dtype, rb + 1)? * yh
                        + read_float_at(&tb, dtype, rb + 2)? * zd
                        + read_float_at(&tb, dtype, rb + 3)?;
                    write_float_at(&mut ob, dtype, gid * 3 + r, v)?;
                }
            }
        }
        out_buf.write_from_host_bytes(&ob)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn sim_fft1d(
        x_buf: &RocmBuffer,
        out_buf: &RocmBuffer,
        x_off: usize,
        outer: usize,
        axis_len: usize,
        inner: usize,
        input_is_complex: bool,
        inverse: bool,
        norm_scale: f64,
        dtype: DType,
    ) -> FireResult<()> {
        let xb = x_buf.read_to_host_bytes()?;
        let total = outer * axis_len * inner;
        let mut ob = vec![0u8; total * 8];
        let sign = if inverse { 1.0f64 } else { -1.0f64 };
        for gid in 0..total {
            let i = gid % inner;
            let tmp = gid / inner;
            let k = tmp % axis_len;
            let o = tmp / axis_len;
            let base = x_off + o * axis_len * inner + i;
            let mut acc_re = 0.0f64;
            let mut acc_im = 0.0f64;
            for j in 0..axis_len {
                let pos = base + j * inner;
                let (x_re, x_im) = if input_is_complex {
                    let s = pos * 8;
                    if s + 8 > xb.len() {
                        return Err(FireError::OutOfBounds("mock fft1d complex OOB".into()));
                    }
                    let re = f32::from_le_bytes([xb[s], xb[s + 1], xb[s + 2], xb[s + 3]]);
                    let im = f32::from_le_bytes([xb[s + 4], xb[s + 5], xb[s + 6], xb[s + 7]]);
                    (f64::from(re), f64::from(im))
                } else {
                    (f64::from(read_float_at(&xb, dtype, pos)?), 0.0)
                };
                let rem = (j * k) % axis_len;
                let angle = sign * 2.0 * PI * (rem as f64) / (axis_len as f64);
                let (s, c) = angle.sin_cos();
                acc_re += x_re * c - x_im * s;
                acc_im += x_re * s + x_im * c;
            }
            let out_re = (acc_re * norm_scale) as f32;
            let out_im = (acc_im * norm_scale) as f32;
            ob[gid * 8..gid * 8 + 4].copy_from_slice(&out_re.to_le_bytes());
            ob[gid * 8 + 4..gid * 8 + 8].copy_from_slice(&out_im.to_le_bytes());
        }
        out_buf.write_from_host_bytes(&ob)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn sim_csr_spmm(
        crow_buf: &RocmBuffer,
        col_buf: &RocmBuffer,
        val_buf: &RocmBuffer,
        rhs_buf: &RocmBuffer,
        out_buf: &RocmBuffer,
        crow_off: usize,
        col_off: usize,
        val_off: usize,
        rhs_off: usize,
        rhs_sr: usize,
        rhs_sc: usize,
        m: usize,
        k: usize,
        n: usize,
        nnz: usize,
        crow_dtype: DType,
        col_dtype: DType,
        dtype: DType,
    ) -> FireResult<()> {
        let crb = crow_buf.read_to_host_bytes()?;
        let clb = col_buf.read_to_host_bytes()?;
        let vb = val_buf.read_to_host_bytes()?;
        let rb = rhs_buf.read_to_host_bytes()?;
        let mut ob = vec![0u8; m * n * dtype.byte_size()];
        for row in 0..m {
            let start = read_i64_at(&crb, crow_dtype, crow_off + row)?;
            let end = read_i64_at(&crb, crow_dtype, crow_off + row + 1)?;
            if start < 0
                || end < start
                || (end as usize) > nnz
                || (row == 0 && start != 0)
                || (row + 1 == m && (end as usize) != nnz)
            {
                return Err(FireError::InvalidArgument(format!(
                    "csr_spmm: invalid row slice [{start}..{end}) at row {row} for nnz={nnz}"
                )));
            }
            for p in (start as usize)..(end as usize) {
                let c = read_i64_at(&clb, col_dtype, col_off + p)?;
                if c < 0 || (c as usize) >= k {
                    return Err(FireError::OutOfBounds(format!(
                        "csr_spmm: column index {c} out of bounds for k={k}"
                    )));
                }
            }
            for col_j in 0..n {
                let mut acc = 0.0f32;
                for p in (start as usize)..(end as usize) {
                    let c = read_i64_at(&clb, col_dtype, col_off + p)? as usize;
                    let av = read_float_at(&vb, dtype, val_off + p)?;
                    let bv = read_float_at(&rb, dtype, rhs_off + c * rhs_sr + col_j * rhs_sc)?;
                    acc += av * bv;
                }
                write_float_at(&mut ob, dtype, row * n + col_j, acc)?;
            }
        }
        if n > 0 {
            out_buf.write_from_host_bytes(&ob)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rocm::ops_dispatch::{mock_rocm_launch_count, new_mock_rocm_context};

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn i32_bytes(vals: &[i32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn read_f32s(buf: &RocmBuffer) -> Vec<f32> {
        let bytes = buf.read_to_host_bytes().expect("d2h");
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect()
    }

    fn read_i64s(buf: &RocmBuffer) -> Vec<i64> {
        let bytes = buf.read_to_host_bytes().expect("d2h");
        bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&c| i64::from_le_bytes(c))
            .collect()
    }

    fn view<'a>(
        buf: &'a StorageBuffer,
        shape: &'a Shape,
        strides: &'a Strides,
        dtype: DType,
    ) -> TensorView<'a> {
        TensorView {
            buf,
            shape,
            strides,
            offset: 0,
            dtype,
        }
    }

    #[test]
    fn wave12_rocm_21_dispatch_methods_execute_and_verify_math_on_mock_context() {
        let ctx = new_mock_rocm_context(792).expect("mock rocm context");
        let before = mock_rocm_launch_count();

        // 1 & 2. logsumexp fwd + bwd
        let s23 = Shape::new(&[2, 3]);
        let st23 = Strides::contiguous(&s23);
        let s2 = Shape::new(&[2]);
        let st2 = Strides::contiguous(&s2);
        let x_buf = StorageBuffer::Rocm(
            ctx.alloc_from_bytes(&f32_bytes(&[1.0, 2.0, 3.0, -1.0, 0.0, 1.0]))
                .expect("x"),
        );
        let xv = view(&x_buf, &s23, &st23, DType::F32);
        let lse_rb = ctx.run_wave12_logsumexp_fwd(xv, 1, false).expect("lse fwd");
        let lse_vals = read_f32s(&lse_rb);
        let exp0 = 3.0f32 + ((-2.0f32).exp() + (-1.0f32).exp() + 1.0).ln();
        assert!((lse_vals[0] - exp0).abs() < 1e-5);
        let go_buf =
            StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&[1.0, 2.0])).expect("go"));
        let lse_sb = StorageBuffer::Rocm(lse_rb);
        let lse_bwd = ctx
            .run_wave12_logsumexp_bwd(
                view(&go_buf, &s2, &st2, DType::F32),
                xv,
                view(&lse_sb, &s2, &st2, DType::F32),
                1,
            )
            .expect("lse bwd");
        let lse_g = read_f32s(&lse_bwd);
        assert!((lse_g[0] + lse_g[1] + lse_g[2] - 1.0).abs() < 1e-5);
        assert!((lse_g[3] + lse_g[4] + lse_g[5] - 2.0).abs() < 1e-5);

        // 3 & 4. amax/amin fwd + bwd (with tie splitting)
        let tie_buf = StorageBuffer::Rocm(
            ctx.alloc_from_bytes(&f32_bytes(&[5.0, 5.0, 1.0, 2.0, 4.0, 4.0]))
                .expect("tie"),
        );
        let tie_v = view(&tie_buf, &s23, &st23, DType::F32);
        let amax_rb = ctx
            .run_wave12_amax_amin_fwd(tie_v, 1, false, true)
            .expect("amax fwd");
        assert_eq!(read_f32s(&amax_rb), vec![5.0, 4.0]);
        let amax_sb = StorageBuffer::Rocm(amax_rb);
        let amax_bwd = ctx
            .run_wave12_amax_amin_bwd(
                view(&go_buf, &s2, &st2, DType::F32),
                tie_v,
                view(&amax_sb, &s2, &st2, DType::F32),
                1,
            )
            .expect("amax bwd");
        assert_eq!(read_f32s(&amax_bwd), vec![0.5, 0.5, 0.0, 0.0, 1.0, 1.0]);

        // 5. nan_reduce
        let nan_buf = StorageBuffer::Rocm(
            ctx.alloc_from_bytes(&f32_bytes(&[1.0, f32::NAN, 3.0, f32::NAN, 4.0, 6.0]))
                .expect("nan"),
        );
        let nan_mean = ctx
            .run_wave12_nan_reduce(view(&nan_buf, &s23, &st23, DType::F32), 1, true)
            .expect("nanmean");
        assert_eq!(read_f32s(&nan_mean), vec![2.0, 5.0]);

        // 6 & 7. prod fwd + zero-safe bwd
        let prod_buf = StorageBuffer::Rocm(
            ctx.alloc_from_bytes(&f32_bytes(&[2.0, 3.0, 4.0, 0.0, 5.0, 6.0]))
                .expect("prod"),
        );
        let prod_v = view(&prod_buf, &s23, &st23, DType::F32);
        let prod_rb = ctx.run_wave12_prod_fwd(prod_v, 1, false).expect("prod fwd");
        assert_eq!(read_f32s(&prod_rb), vec![24.0, 0.0]);
        let prod_bwd = ctx
            .run_wave12_prod_bwd(view(&go_buf, &s2, &st2, DType::F32), prod_v, 1)
            .expect("prod bwd");
        assert_eq!(read_f32s(&prod_bwd), vec![12.0, 8.0, 6.0, 60.0, 0.0, 0.0]);

        // 8. addcmul / addcdiv (with broadcasting)
        let s21 = Shape::new(&[2, 1]);
        let st21 = Strides::contiguous(&s21);
        let s13 = Shape::new(&[1, 3]);
        let st13 = Strides::contiguous(&s13);
        let t1_buf =
            StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&[2.0, 3.0])).expect("t1"));
        let t2_buf = StorageBuffer::Rocm(
            ctx.alloc_from_bytes(&f32_bytes(&[1.0, 2.0, 4.0]))
                .expect("t2"),
        );
        let acm = ctx
            .run_wave12_addcmul_addcdiv(
                xv,
                view(&t1_buf, &s21, &st21, DType::F32),
                view(&t2_buf, &s13, &st13, DType::F32),
                0.5,
                false,
            )
            .expect("addcmul");
        assert_eq!(read_f32s(&acm), vec![2.0, 4.0, 7.0, 0.5, 3.0, 7.0]);

        // 9. predicates + nan_to_num (0=isnan, 1=isinf, 2=isfinite, 3=isposinf, 4=isneginf, 5=nan_to_num, 6=isclose, 7=signbit)
        let s4 = Shape::new(&[4]);
        let st4 = Strides::contiguous(&s4);
        let p_buf = StorageBuffer::Rocm(
            ctx.alloc_from_bytes(&f32_bytes(&[
                1.0,
                f32::NAN,
                f32::INFINITY,
                f32::NEG_INFINITY,
            ]))
            .expect("p"),
        );
        let pv = view(&p_buf, &s4, &st4, DType::F32);
        let isn = ctx
            .run_wave12_predicates(pv, 0, 0.0, 0.0, 0.0)
            .expect("isnan");
        assert_eq!(isn.read_to_host_bytes().expect("d2h"), vec![0, 1, 0, 0]);
        let isf = ctx
            .run_wave12_predicates(pv, 2, 0.0, 0.0, 0.0)
            .expect("isfinite");
        assert_eq!(isf.read_to_host_bytes().expect("d2h"), vec![1, 0, 0, 0]);
        let n2n = ctx
            .run_wave12_predicates(pv, 5, 0.0, 10.0, -10.0)
            .expect("nan_to_num");
        assert_eq!(read_f32s(&n2n), vec![1.0, 0.0, 10.0, -10.0]);
        let sb = ctx
            .run_wave12_predicates(pv, 7, 0.0, 0.0, 0.0)
            .expect("signbit");
        assert_eq!(sb.read_to_host_bytes().expect("d2h"), vec![0, 0, 0, 1]);

        // 10 & 11. scatter_reduce fwd + bwd
        let dst_buf = StorageBuffer::Rocm(
            ctx.alloc_from_bytes(&f32_bytes(&[10.0, 20.0, 30.0, 40.0]))
                .expect("dst"),
        );
        let idx_buf = StorageBuffer::Rocm(
            ctx.alloc_from_bytes(&i32_bytes(&[0, 1, 1, 3]))
                .expect("idx"),
        );
        let src_buf = StorageBuffer::Rocm(
            ctx.alloc_from_bytes(&f32_bytes(&[1.0, 2.0, 3.0, 4.0]))
                .expect("src"),
        );
        let dst_v = view(&dst_buf, &s4, &st4, DType::F32);
        let idx_v = view(&idx_buf, &s4, &st4, DType::I32);
        let src_v = view(&src_buf, &s4, &st4, DType::F32);
        let sc_out = ctx
            .run_wave12_scatter_reduce_fwd(dst_v, 0, idx_v, src_v, 0, true)
            .expect("scatter fwd");
        assert_eq!(read_f32s(&sc_out), vec![11.0, 25.0, 30.0, 44.0]);
        let sc_go = StorageBuffer::Rocm(
            ctx.alloc_from_bytes(&f32_bytes(&[1.0, 2.0, 3.0, 4.0]))
                .expect("sc_go"),
        );
        let sc_out_sb = StorageBuffer::Rocm(sc_out);
        let (gd, gs) = ctx
            .run_wave12_scatter_reduce_bwd(
                view(&sc_go, &s4, &st4, DType::F32),
                view(&sc_out_sb, &s4, &st4, DType::F32),
                dst_v,
                0,
                idx_v,
                src_v,
                0,
                true,
            )
            .expect("scatter bwd");
        assert_eq!(read_f32s(&gd), vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(read_f32s(&gs), vec![1.0, 2.0, 2.0, 4.0]);

        // 12 & 13. segment_reduce fwd + bwd (0=sum, 1=mean, 2=max, 3=min, 4=prod)
        let len_buf = StorageBuffer::Rocm(ctx.alloc_from_bytes(&i32_bytes(&[2, 2])).expect("len"));
        let len_v = view(&len_buf, &s2, &st2, DType::I32);
        let seg_out = ctx
            .run_wave12_segment_reduce_fwd(src_v, len_v, 1, None)
            .expect("seg mean fwd");
        assert_eq!(read_f32s(&seg_out), vec![1.5, 3.5]);
        let seg_out_sb = StorageBuffer::Rocm(seg_out);
        let seg_bwd = ctx
            .run_wave12_segment_reduce_bwd(
                view(&go_buf, &s2, &st2, DType::F32),
                view(&seg_out_sb, &s2, &st2, DType::F32),
                src_v,
                len_v,
                1,
            )
            .expect("seg mean bwd");
        assert_eq!(read_f32s(&seg_bwd), vec![0.5, 0.5, 1.0, 1.0]);

        // 14. order_stats (0=median, 1=quantile, 2=kthvalue, 3=mode)
        let (med_v, med_i) = ctx.run_wave12_order_stats(xv, 1, 0, 0.0).expect("median");
        assert_eq!(read_f32s(&med_v), vec![2.0, 0.0]);
        assert_eq!(read_i64s(&med_i), vec![1, 1]);
        let (q_v, _q_i) = ctx
            .run_wave12_order_stats(xv, 1, 1, 0.75)
            .expect("quantile");
        assert_eq!(read_f32s(&q_v), vec![2.5, 0.5]);
        // Non-contiguous transposed view check (shape [3, 2], strides [1, 3])
        let s32 = Shape::new(&[3, 2]);
        let st_t = Strides::new(&[1, 3]);
        let xt_prod = ctx
            .run_wave12_prod_fwd(view(&x_buf, &s32, &st_t, DType::F32), 1, false)
            .expect("non-contiguous prod");
        assert_eq!(read_f32s(&xt_prod), vec![-1.0, 0.0, 3.0]);

        // 15. conv3d_fwd
        let s_c3_in = Shape::new(&[1, 1, 2, 2, 2]);
        let st_c3_in = Strides::contiguous(&s_c3_in);
        let s_c3_w = Shape::new(&[1, 1, 2, 2, 2]);
        let st_c3_w = Strides::contiguous(&s_c3_w);
        let c3_in = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&[1.0; 8])).expect("c3i"));
        let c3_w = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&[2.0; 8])).expect("c3w"));
        let c3_out = ctx
            .run_wave12_conv3d_fwd(
                view(&c3_in, &s_c3_in, &st_c3_in, DType::F32),
                view(&c3_w, &s_c3_w, &st_c3_w, DType::F32),
                None,
                [1, 1, 1],
                [0, 0, 0],
                [1, 1, 1],
                1,
            )
            .expect("conv3d");
        assert_eq!(read_f32s(&c3_out), vec![16.0]);

        // 16. conv_transpose2d_fwd
        let s_ct_in = Shape::new(&[1, 1, 1, 1]);
        let st_ct_in = Strides::contiguous(&s_ct_in);
        let s_ct_w = Shape::new(&[1, 1, 2, 2]);
        let st_ct_w = Strides::contiguous(&s_ct_w);
        let ct_in = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&[3.0])).expect("cti"));
        let ct_w = StorageBuffer::Rocm(
            ctx.alloc_from_bytes(&f32_bytes(&[1.0, 2.0, 3.0, 4.0]))
                .expect("ctw"),
        );
        let ct_out = ctx
            .run_wave12_conv_transpose2d_fwd(
                view(&ct_in, &s_ct_in, &st_ct_in, DType::F32),
                view(&ct_w, &s_ct_w, &st_ct_w, DType::F32),
                None,
                [1, 1],
                [0, 0],
                [0, 0],
                [1, 1],
                1,
            )
            .expect("conv_transpose2d");
        assert_eq!(read_f32s(&ct_out), vec![3.0, 6.0, 9.0, 12.0]);

        // 17, 18, 19. affine_grid + grid_sample fwd + bwd
        let s_th = Shape::new(&[1, 2, 3]);
        let st_th = Strides::contiguous(&s_th);
        let th_buf = StorageBuffer::Rocm(
            ctx.alloc_from_bytes(&f32_bytes(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]))
                .expect("theta"),
        );
        let grid_rb = ctx
            .run_wave12_affine_grid(
                view(&th_buf, &s_th, &st_th, DType::F32),
                &[1, 1, 2, 2],
                true,
            )
            .expect("affine_grid");
        let s_img = Shape::new(&[1, 1, 2, 2]);
        let st_img = Strides::contiguous(&s_img);
        let s_grid = Shape::new(&[1, 2, 2, 2]);
        let st_grid = Strides::contiguous(&s_grid);
        let grid_sb = StorageBuffer::Rocm(grid_rb);
        let gs_out = ctx
            .run_wave12_grid_sample_fwd(
                view(&ct_w, &s_img, &st_img, DType::F32),
                view(&grid_sb, &s_grid, &st_grid, DType::F32),
                0,
                0,
                true,
            )
            .expect("grid_sample fwd");
        assert_eq!(read_f32s(&gs_out), vec![1.0, 2.0, 3.0, 4.0]);
        let gs_go = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&[1.0; 4])).expect("gsgo"));
        let (gs_gi, gs_gg) = ctx
            .run_wave12_grid_sample_bwd(
                view(&gs_go, &s_img, &st_img, DType::F32),
                view(&ct_w, &s_img, &st_img, DType::F32),
                view(&grid_sb, &s_grid, &st_grid, DType::F32),
                0,
                0,
                true,
            )
            .expect("grid_sample bwd");
        assert_eq!(read_f32s(&gs_gi), vec![1.0, 1.0, 1.0, 1.0]);
        assert_eq!(read_f32s(&gs_gg).len(), 8);

        // 20. fft1d
        let fft_out = ctx
            .run_wave12_fft1d(view(&src_buf, &s4, &st4, DType::F32), 0, false, 1.0)
            .expect("fft1d");
        let fft_vals = read_f32s(&fft_out);
        assert!((fft_vals[0] - 10.0).abs() < 1e-4);
        assert!(fft_vals[1].abs() < 1e-4);

        // 21. csr_spmm
        let s3 = Shape::new(&[3]);
        let st3 = Strides::contiguous(&s3);
        let s22 = Shape::new(&[2, 2]);
        let st22 = Strides::contiguous(&s22);
        let crow = StorageBuffer::Rocm(ctx.alloc_from_bytes(&i32_bytes(&[0, 1, 2])).expect("crow"));
        let col = StorageBuffer::Rocm(ctx.alloc_from_bytes(&i32_bytes(&[0, 1])).expect("col"));
        let vals = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&[2.0, 3.0])).expect("val"));
        let rhs = StorageBuffer::Rocm(
            ctx.alloc_from_bytes(&f32_bytes(&[1.0, 4.0, 5.0, 6.0]))
                .expect("rhs"),
        );
        let spmm_out = ctx
            .run_wave12_csr_spmm(
                view(&crow, &s3, &st3, DType::I32),
                view(&col, &s2, &st2, DType::I32),
                view(&vals, &s2, &st2, DType::F32),
                view(&rhs, &s22, &st22, DType::F32),
                2,
                2,
                2,
            )
            .expect("csr_spmm");
        assert_eq!(read_f32s(&spmm_out), vec![2.0, 8.0, 15.0, 18.0]);

        assert!(mock_rocm_launch_count() >= before + 21);
    }

    #[test]
    fn wave12_rocm_remediation_edge_cases_and_parity() {
        let ctx = new_mock_rocm_context(793).expect("mock rocm context");
        let empty_buf = StorageBuffer::Rocm(ctx.alloc_zeroed(0).expect("empty"));

        // 1. segment_reduce_{fwd,bwd}: validate lengths even on total==0 / inner==0 / bad sum
        let s4 = Shape::new(&[4]);
        let st4 = Strides::contiguous(&s4);
        let s2 = Shape::new(&[2]);
        let st2 = Strides::contiguous(&s2);
        let s0 = Shape::new(&[0]);
        let st0 = Strides::contiguous(&s0);
        let s40 = Shape::new(&[4, 0]);
        let st40 = Strides::contiguous(&s40);
        let s20 = Shape::new(&[2, 0]);
        let st20 = Strides::contiguous(&s20);
        let data4 = StorageBuffer::Rocm(
            ctx.alloc_from_bytes(&f32_bytes(&[1.0, 2.0, 3.0, 4.0]))
                .expect("data4"),
        );
        let bad_len = StorageBuffer::Rocm(ctx.alloc_from_bytes(&i32_bytes(&[2, 1])).expect("len"));
        let good_len = StorageBuffer::Rocm(ctx.alloc_from_bytes(&i32_bytes(&[2, 2])).expect("len"));
        let go2 = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&[1.0, 1.0])).expect("go2"));
        assert!(matches!(
            ctx.run_wave12_segment_reduce_fwd(
                view(&data4, &s4, &st4, DType::F32),
                view(&bad_len, &s2, &st2, DType::I32),
                0,
                None,
            ),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            ctx.run_wave12_segment_reduce_fwd(
                view(&data4, &s4, &st4, DType::F32),
                view(&empty_buf, &s0, &st0, DType::I32),
                0,
                None,
            ),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            ctx.run_wave12_segment_reduce_fwd(
                view(&empty_buf, &s40, &st40, DType::F32),
                view(&bad_len, &s2, &st2, DType::I32),
                0,
                None,
            ),
            Err(FireError::InvalidArgument(_))
        ));
        assert_eq!(
            ctx.run_wave12_segment_reduce_fwd(
                view(&empty_buf, &s40, &st40, DType::F32),
                view(&good_len, &s2, &st2, DType::I32),
                0,
                None,
            )
            .expect("inner=0 valid lengths")
            .len(),
            0
        );
        assert!(matches!(
            ctx.run_wave12_segment_reduce_bwd(
                view(&go2, &s2, &st2, DType::F32),
                view(&go2, &s2, &st2, DType::F32),
                view(&data4, &s4, &st4, DType::F32),
                view(&bad_len, &s2, &st2, DType::I32),
                0,
            ),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            ctx.run_wave12_segment_reduce_bwd(
                view(&empty_buf, &s20, &st20, DType::F32),
                view(&empty_buf, &s20, &st20, DType::F32),
                view(&empty_buf, &s40, &st40, DType::F32),
                view(&bad_len, &s2, &st2, DType::I32),
                0,
            ),
            Err(FireError::InvalidArgument(_))
        ));

        // 2. logsumexp axis==0 -> -inf in fwd, 0-byte in bwd; all--inf bwd -> 0.0 (not NaN)
        let lse_empty = ctx
            .run_wave12_logsumexp_fwd(view(&empty_buf, &s20, &st20, DType::F32), 1, false)
            .expect("lse axis=0 fwd");
        assert_eq!(read_f32s(&lse_empty), vec![f32::NEG_INFINITY; 2]);
        let lse_empty_bwd = ctx
            .run_wave12_logsumexp_bwd(
                view(&go2, &s2, &st2, DType::F32),
                view(&empty_buf, &s20, &st20, DType::F32),
                view(&go2, &s2, &st2, DType::F32),
                1,
            )
            .expect("lse axis=0 bwd");
        assert_eq!(lse_empty_bwd.len(), 0);
        let s12 = Shape::new(&[1, 2]);
        let st12 = Strides::contiguous(&s12);
        let s1 = Shape::new(&[1]);
        let st1 = Strides::contiguous(&s1);
        let ninf2 = StorageBuffer::Rocm(
            ctx.alloc_from_bytes(&f32_bytes(&[f32::NEG_INFINITY, f32::NEG_INFINITY]))
                .expect("ninf2"),
        );
        let ninf1 = StorageBuffer::Rocm(
            ctx.alloc_from_bytes(&f32_bytes(&[f32::NEG_INFINITY]))
                .expect("ninf1"),
        );
        let one1 = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&[1.0])).expect("one1"));
        let lse_ninf_bwd = ctx
            .run_wave12_logsumexp_bwd(
                view(&one1, &s1, &st1, DType::F32),
                view(&ninf2, &s12, &st12, DType::F32),
                view(&ninf1, &s1, &st1, DType::F32),
                1,
            )
            .expect("lse all--inf bwd");
        assert_eq!(read_f32s(&lse_ninf_bwd), vec![0.0, 0.0]);

        // 3. amax_amin_bwd PyTorch 2.14.1 alignment (NaN y / ties==0 -> all NaN; 0.0 * inf -> NaN)
        let x12 = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&[2.0, 1.0])).expect("x12"));
        let y_nan =
            StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&[f32::NAN])).expect("ynan"));
        let y_miss = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&[5.0])).expect("ymiss"));
        let y_hit = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&[2.0])).expect("yhit"));
        let g_inf = StorageBuffer::Rocm(
            ctx.alloc_from_bytes(&f32_bytes(&[f32::INFINITY]))
                .expect("ginf"),
        );
        let bwd_nan = ctx
            .run_wave12_amax_amin_bwd(
                view(&one1, &s1, &st1, DType::F32),
                view(&x12, &s12, &st12, DType::F32),
                view(&y_nan, &s1, &st1, DType::F32),
                1,
            )
            .expect("amax bwd y=NaN");
        assert!(read_f32s(&bwd_nan).iter().all(|v| v.is_nan()));
        let bwd_miss = ctx
            .run_wave12_amax_amin_bwd(
                view(&one1, &s1, &st1, DType::F32),
                view(&x12, &s12, &st12, DType::F32),
                view(&y_miss, &s1, &st1, DType::F32),
                1,
            )
            .expect("amax bwd ties==0");
        assert!(read_f32s(&bwd_miss).iter().all(|v| v.is_nan()));
        let bwd_inf = ctx
            .run_wave12_amax_amin_bwd(
                view(&g_inf, &s1, &st1, DType::F32),
                view(&x12, &s12, &st12, DType::F32),
                view(&y_hit, &s1, &st1, DType::F32),
                1,
            )
            .expect("amax bwd g=inf");
        let bwd_inf_v = read_f32s(&bwd_inf);
        assert!(bwd_inf_v[0].is_infinite() && bwd_inf_v[0] > 0.0);
        assert!(bwd_inf_v[1].is_nan());

        // 4. prod_bwd underflow (nzp == 0.0 -> recompute fallback)
        let s13 = Shape::new(&[1, 3]);
        let st13 = Strides::contiguous(&s13);
        let x_uf = StorageBuffer::Rocm(
            ctx.alloc_from_bytes(&f32_bytes(&[1e-25, 1e-25, 1e25]))
                .expect("x_uf"),
        );
        let pb_uf = ctx
            .run_wave12_prod_bwd(
                view(&one1, &s1, &st1, DType::F32),
                view(&x_uf, &s13, &st13, DType::F32),
                1,
            )
            .expect("prod_bwd underflow");
        let pb_v = read_f32s(&pb_uf);
        assert!((pb_v[0] - 1.0).abs() < 1e-5);
        assert!((pb_v[1] - 1.0).abs() < 1e-5);
        assert_eq!(pb_v[2], 0.0);

        // 5. scatter_reduce_{fwd,bwd} empty index & Amax/Amin untouched NaN slot
        let s22 = Shape::new(&[2, 2]);
        let st22 = Strides::contiguous(&s22);
        let s05 = Shape::new(&[0, 5]);
        let st05 = Strides::contiguous(&s05);
        let s02 = Shape::new(&[0, 2]);
        let st02 = Strides::contiguous(&s02);
        let dst_nan = StorageBuffer::Rocm(
            ctx.alloc_from_bytes(&f32_bytes(&[1.0, f32::NAN, 3.0, 4.0]))
                .expect("dst_nan"),
        );
        let go_22 = StorageBuffer::Rocm(
            ctx.alloc_from_bytes(&f32_bytes(&[10.0, 20.0, 30.0, 40.0]))
                .expect("go_22"),
        );
        let sc_empty_fwd = ctx
            .run_wave12_scatter_reduce_fwd(
                view(&dst_nan, &s22, &st22, DType::F32),
                1,
                view(&empty_buf, &s05, &st05, DType::I32),
                view(&empty_buf, &s02, &st02, DType::F32),
                3,
                true,
            )
            .expect("scatter empty idx fwd");
        let sc_fwd_v = read_f32s(&sc_empty_fwd);
        assert_eq!(sc_fwd_v[0], 1.0);
        assert!(sc_fwd_v[1].is_nan());
        assert_eq!(sc_fwd_v[2], 3.0);
        assert_eq!(sc_fwd_v[3], 4.0);
        let (gd_empty, gs_empty) = ctx
            .run_wave12_scatter_reduce_bwd(
                view(&go_22, &s22, &st22, DType::F32),
                view(&dst_nan, &s22, &st22, DType::F32),
                view(&dst_nan, &s22, &st22, DType::F32),
                1,
                view(&empty_buf, &s05, &st05, DType::I32),
                view(&empty_buf, &s02, &st02, DType::F32),
                3,
                true,
            )
            .expect("scatter empty idx bwd");
        let gd_v = read_f32s(&gd_empty);
        assert_eq!(gd_v[0], 10.0);
        assert!(gd_v[1].is_nan());
        assert_eq!(gd_v[2], 30.0);
        assert_eq!(gd_v[3], 40.0);
        assert_eq!(gs_empty.len(), 0);

        // 6. csr_spmm m > 0, n == 0 validation and error variant decoding
        let s3 = Shape::new(&[3]);
        let st3 = Strides::contiguous(&s3);
        let s30 = Shape::new(&[3, 0]);
        let st30 = Strides::contiguous(&s30);
        let crow_ok =
            StorageBuffer::Rocm(ctx.alloc_from_bytes(&i32_bytes(&[0, 1, 1])).expect("crow"));
        let crow_bad = StorageBuffer::Rocm(
            ctx.alloc_from_bytes(&i32_bytes(&[0, 2, 1]))
                .expect("crow_bad"),
        );
        let crow_short = StorageBuffer::Rocm(
            ctx.alloc_from_bytes(&i32_bytes(&[0, 0, 0]))
                .expect("crow_short"),
        );
        let col_ok = StorageBuffer::Rocm(ctx.alloc_from_bytes(&i32_bytes(&[2])).expect("col_ok"));
        let col_oob = StorageBuffer::Rocm(ctx.alloc_from_bytes(&i32_bytes(&[3])).expect("col_oob"));
        let val1 = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&[1.0])).expect("val1"));
        assert_eq!(
            ctx.run_wave12_csr_spmm(
                view(&crow_ok, &s3, &st3, DType::I32),
                view(&col_ok, &s1, &st1, DType::I32),
                view(&val1, &s1, &st1, DType::F32),
                view(&empty_buf, &s30, &st30, DType::F32),
                2,
                3,
                0,
            )
            .expect("csr n=0 ok")
            .len(),
            0
        );
        assert!(matches!(
            ctx.run_wave12_csr_spmm(
                view(&crow_bad, &s3, &st3, DType::I32),
                view(&col_ok, &s1, &st1, DType::I32),
                view(&val1, &s1, &st1, DType::F32),
                view(&empty_buf, &s30, &st30, DType::F32),
                2,
                3,
                0,
            ),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            ctx.run_wave12_csr_spmm(
                view(&crow_short, &s3, &st3, DType::I32),
                view(&col_ok, &s1, &st1, DType::I32),
                view(&val1, &s1, &st1, DType::F32),
                view(&empty_buf, &s30, &st30, DType::F32),
                2,
                3,
                0,
            ),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            ctx.run_wave12_csr_spmm(
                view(&crow_ok, &s3, &st3, DType::I32),
                view(&col_oob, &s1, &st1, DType::I32),
                view(&val1, &s1, &st1, DType::F32),
                view(&empty_buf, &s30, &st30, DType::F32),
                2,
                3,
                0,
            ),
            Err(FireError::OutOfBounds(_))
        ));

        // 7. amax_amin_fwd & order_stats validate axis==0 / q / k before slices==0 early return
        let s00 = Shape::new(&[0, 0]);
        let st00 = Strides::contiguous(&s00);
        let s03 = Shape::new(&[0, 3]);
        let st03 = Strides::contiguous(&s03);
        assert!(matches!(
            ctx.run_wave12_amax_amin_fwd(view(&empty_buf, &s00, &st00, DType::F32), 1, false, true),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            ctx.run_wave12_order_stats(view(&empty_buf, &s00, &st00, DType::F32), 1, 0, 0.0),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            ctx.run_wave12_order_stats(view(&empty_buf, &s03, &st03, DType::F32), 1, 1, 1.5),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            ctx.run_wave12_order_stats(view(&empty_buf, &s03, &st03, DType::F32), 1, 2, 4.0),
            Err(FireError::InvalidArgument(_))
        ));

        // 8. quantile infinity / wide-range interpolation stability
        let q_inf = StorageBuffer::Rocm(
            ctx.alloc_from_bytes(&f32_bytes(&[1.0, f32::INFINITY]))
                .expect("q_inf"),
        );
        let (qv0, _) = ctx
            .run_wave12_order_stats(view(&q_inf, &s12, &st12, DType::F32), 1, 1, 0.0)
            .expect("q=0 with +inf");
        assert_eq!(read_f32s(&qv0), vec![1.0]);
        let q_wide = StorageBuffer::Rocm(
            ctx.alloc_from_bytes(&f32_bytes(&[-3e38, 3e38]))
                .expect("q_wide"),
        );
        let (qvw, _) = ctx
            .run_wave12_order_stats(view(&q_wide, &s12, &st12, DType::F32), 1, 1, 0.5)
            .expect("q=0.5 wide range");
        assert!(read_f32s(&qvw)[0].is_finite());

        // 9. conv3d_fwd & conv_transpose2d_fwd with c_in==0 preserve bias
        let bias1 = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&[7.5])).expect("bias1"));
        let sc3_x = Shape::new(&[1, 0, 1, 1, 1]);
        let stc3_x = Strides::contiguous(&sc3_x);
        let sc3_w = Shape::new(&[1, 0, 1, 1, 1]);
        let stc3_w = Strides::contiguous(&sc3_w);
        let c3_zero_in = ctx
            .run_wave12_conv3d_fwd(
                view(&empty_buf, &sc3_x, &stc3_x, DType::F32),
                view(&empty_buf, &sc3_w, &stc3_w, DType::F32),
                Some(view(&bias1, &s1, &st1, DType::F32)),
                [1, 1, 1],
                [0, 0, 0],
                [1, 1, 1],
                1,
            )
            .expect("conv3d c_in=0");
        assert_eq!(read_f32s(&c3_zero_in), vec![7.5]);

        let sct_x = Shape::new(&[1, 0, 1, 1]);
        let stct_x = Strides::contiguous(&sct_x);
        let sct_w = Shape::new(&[0, 1, 1, 1]);
        let stct_w = Strides::contiguous(&sct_w);
        let ct_zero_in = ctx
            .run_wave12_conv_transpose2d_fwd(
                view(&empty_buf, &sct_x, &stct_x, DType::F32),
                view(&empty_buf, &sct_w, &stct_w, DType::F32),
                Some(view(&bias1, &s1, &st1, DType::F32)),
                [1, 1],
                [0, 0],
                [0, 0],
                [1, 1],
                1,
            )
            .expect("conv_transpose2d c_in=0");
        assert_eq!(read_f32s(&ct_zero_in), vec![7.5]);
    }

    #[test]
    fn r13_03_scatter_and_segment_reduce_u64_and_ext_int_regression() {
        let ctx = new_mock_rocm_context(927).expect("mock ctx");

        let u64_bytes =
            |vals: &[u64]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let read_u64s = |buf: &RocmBuffer| -> Vec<u64> {
            buf.read_to_host_bytes()
                .expect("d2h u64")
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| u64::from_le_bytes(*c))
                .collect()
        };
        let i16_bytes =
            |vals: &[i16]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let read_i16s = |buf: &RocmBuffer| -> Vec<i16> {
            buf.read_to_host_bytes()
                .expect("d2h i16")
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| i16::from_le_bytes(*c))
                .collect()
        };
        let u16_bytes =
            |vals: &[u16]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let read_u16s = |buf: &RocmBuffer| -> Vec<u16> {
            buf.read_to_host_bytes()
                .expect("d2h u16")
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes(*c))
                .collect()
        };
        let u32_bytes =
            |vals: &[u32]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let read_u32s = |buf: &RocmBuffer| -> Vec<u32> {
            buf.read_to_host_bytes()
                .expect("d2h u32")
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect()
        };

        // 1. CRITICAL-1: U64 scatter_reduce_fwd mean (mode=2), amax (mode=3), amin (mode=4)
        let s2 = Shape::new(&[2]);
        let st2 = Strides::contiguous(&s2);
        let hi = (1u64 << 63) + 10;
        let dst_u64 =
            StorageBuffer::Rocm(ctx.alloc_from_bytes(&u64_bytes(&[hi, 20])).expect("dst"));
        let src_u64 =
            StorageBuffer::Rocm(ctx.alloc_from_bytes(&u64_bytes(&[10, hi])).expect("src"));
        let idx_i32 = StorageBuffer::Rocm(ctx.alloc_from_bytes(&i32_bytes(&[0, 1])).expect("idx"));

        // mean (mode=2, include_self=true): slot 0 = (hi + 10) / 2 = (1<<62) + 10, slot 1 = (20 + hi) / 2 = (1<<62) + 15
        let mean_out = ctx
            .run_wave12_scatter_reduce_fwd(
                view(&dst_u64, &s2, &st2, DType::U64),
                0,
                view(&idx_i32, &s2, &st2, DType::I32),
                view(&src_u64, &s2, &st2, DType::U64),
                2,
                true,
            )
            .expect("u64 scatter mean");
        assert_eq!(
            read_u64s(&mean_out),
            vec![(1u64 << 62) + 10, (1u64 << 62) + 15]
        );

        // amax (mode=3) & amin (mode=4) must compare unsignedly (hi > 20 > 10)
        let amax_out = ctx
            .run_wave12_scatter_reduce_fwd(
                view(&dst_u64, &s2, &st2, DType::U64),
                0,
                view(&idx_i32, &s2, &st2, DType::I32),
                view(&src_u64, &s2, &st2, DType::U64),
                3,
                true,
            )
            .expect("u64 scatter amax");
        assert_eq!(read_u64s(&amax_out), vec![hi, hi]);

        let amin_out = ctx
            .run_wave12_scatter_reduce_fwd(
                view(&dst_u64, &s2, &st2, DType::U64),
                0,
                view(&idx_i32, &s2, &st2, DType::I32),
                view(&src_u64, &s2, &st2, DType::U64),
                4,
                true,
            )
            .expect("u64 scatter amin");
        assert_eq!(read_u64s(&amin_out), vec![10, 20]);

        // 2. MAJOR-2: segment_reduce_fwd empty-segment identities for I16, U16, U32 & U64 high initial
        let lens_buf =
            StorageBuffer::Rocm(ctx.alloc_from_bytes(&i32_bytes(&[0, 2])).expect("lens"));

        let d_i16 =
            StorageBuffer::Rocm(ctx.alloc_from_bytes(&i16_bytes(&[-500, 42])).expect("i16"));
        let max_i16 = ctx
            .run_wave12_segment_reduce_fwd(
                view(&d_i16, &s2, &st2, DType::I16),
                view(&lens_buf, &s2, &st2, DType::I32),
                2,
                None,
            )
            .expect("i16 seg max");
        assert_eq!(read_i16s(&max_i16), vec![i16::MIN, 42]);
        let min_i16 = ctx
            .run_wave12_segment_reduce_fwd(
                view(&d_i16, &s2, &st2, DType::I16),
                view(&lens_buf, &s2, &st2, DType::I32),
                3,
                None,
            )
            .expect("i16 seg min");
        assert_eq!(read_i16s(&min_i16), vec![i16::MAX, -500]);

        let d_u16 = StorageBuffer::Rocm(
            ctx.alloc_from_bytes(&u16_bytes(&[100, 50000]))
                .expect("u16"),
        );
        let max_u16 = ctx
            .run_wave12_segment_reduce_fwd(
                view(&d_u16, &s2, &st2, DType::U16),
                view(&lens_buf, &s2, &st2, DType::I32),
                2,
                None,
            )
            .expect("u16 seg max");
        assert_eq!(read_u16s(&max_u16), vec![0, 50000]);
        let min_u16 = ctx
            .run_wave12_segment_reduce_fwd(
                view(&d_u16, &s2, &st2, DType::U16),
                view(&lens_buf, &s2, &st2, DType::I32),
                3,
                None,
            )
            .expect("u16 seg min");
        assert_eq!(read_u16s(&min_u16), vec![u16::MAX, 100]);

        let d_u32 = StorageBuffer::Rocm(
            ctx.alloc_from_bytes(&u32_bytes(&[7, 3_000_000_000]))
                .expect("u32"),
        );
        let max_u32 = ctx
            .run_wave12_segment_reduce_fwd(
                view(&d_u32, &s2, &st2, DType::U32),
                view(&lens_buf, &s2, &st2, DType::I32),
                2,
                None,
            )
            .expect("u32 seg max");
        assert_eq!(read_u32s(&max_u32), vec![0, 3_000_000_000]);
        let min_u32 = ctx
            .run_wave12_segment_reduce_fwd(
                view(&d_u32, &s2, &st2, DType::U32),
                view(&lens_buf, &s2, &st2, DType::I32),
                3,
                None,
            )
            .expect("u32 seg min");
        assert_eq!(read_u32s(&min_u32), vec![u32::MAX, 7]);

        // U64 segment max with high initial (> 2^63) avoids f64 round-trip corruption
        let init_val = (1u64 << 63) + (1u64 << 54);
        let d_u64 = StorageBuffer::Rocm(
            ctx.alloc_from_bytes(&u64_bytes(&[100, init_val + 4096]))
                .expect("u64"),
        );
        let max_u64 = ctx
            .run_wave12_segment_reduce_fwd(
                view(&d_u64, &s2, &st2, DType::U64),
                view(&lens_buf, &s2, &st2, DType::I32),
                2,
                Some(init_val as f64),
            )
            .expect("u64 seg max high init");
        assert_eq!(read_u64s(&max_u64), vec![init_val, init_val + 4096]);
    }
}
