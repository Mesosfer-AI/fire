//! NanoChat zero-fallback native CUDA launchers on [`crate::cuda::CudaContext`] and their
//! host-RAM mock CUDA kernel evaluator (`try_eval_mock_nanochat_kernel`).
//!
//! Covers:
//! 1. Broadcast binary (`launch_binary_broadcast`, `run_binary_broadcast`) across `F32`/`F16`/`BF16`
//!    and all 8 integer dtypes (`I8..U64`) up to rank 8.
//! 2. Broadcast linear interpolation (`launch_lerp_scalar`, `run_lerp_scalar`,
//!    `launch_lerp_tensor`, `run_lerp_tensor`) up to rank 8.
//! 3. Elementwise clamp forward & backward (`run_clamp`, `run_clamp_backward`).
//! 4. Fused extended cross-entropy forward, backward, and valid-target counter
//!    (`run_cross_entropy_ext`, `run_cross_entropy_ext_backward`,
//!    `run_cross_entropy_ext_backward_scaled`, `run_count_valid_targets`).
//! 5. Fused shared-memory `RMSNorm` backward (`run_rms_norm_backward`).
//! 6. Analytical unary backward (`launch_unary_bwd`, `run_unary_backward`) for all 32 [`UnaryOp`]s.
//! 7. Native async embedding forward & atomic `F32`-accumulated backward (`run_embedding`,
//!    `run_embedding_backward`; out-of-bounds indices zero/skip without host readback sync).
//! 8. Half-split RoPE forward & backward (`run_apply_rope`, `run_apply_rope_backward`).
//! 9. Strided in-place mutators (`launch_fill_strided`, `run_fill_strided`,
//!    `launch_copy_into_strided`, `launch_axpy_strided`).

use std::ffi::c_void;
use std::ptr;

use fire_types::{DType, FireError, FireResult, Shape, Strides};

use crate::cpu::elementwise::{apply_binary_f32, erf_f64, quantize_bound_f64};
use crate::cpu::fused::{
    validate_cross_entropy_ext, validate_cross_entropy_ext_backward, validate_embedding,
    validate_embedding_backward, validate_rms_norm_backward,
};
use crate::cpu::write_float_at;
use crate::cuda::kernels::{cuda_binary_op_code, cuda_unary_op_code};
use crate::cuda::kernels_nanochat::{
    cuda_nanochat_binary_dtype_code, cuda_nanochat_float_dtype_code, encode_fill_pattern_16,
    Broadcast2Meta, Broadcast3Meta, Strided1Meta, CUDA_NANOCHAT_ADAMW_F32_SRC,
    CUDA_NANOCHAT_APPLY_ROPE_BWD_SRC, CUDA_NANOCHAT_APPLY_ROPE_FWD_SRC,
    CUDA_NANOCHAT_AXPY_STRIDED_SRC, CUDA_NANOCHAT_BINARY_BROADCAST_SRC,
    CUDA_NANOCHAT_CE_EXT_FWD_SRC, CUDA_NANOCHAT_CE_REDUCE_FINALIZE_SRC,
    CUDA_NANOCHAT_CLAMP_BWD_SRC, CUDA_NANOCHAT_CLAMP_SRC, CUDA_NANOCHAT_COPY_INTO_STRIDED_SRC,
    CUDA_NANOCHAT_COUNT_VALID_TARGETS_SRC, CUDA_NANOCHAT_EMBEDDING_BWD_SRC,
    CUDA_NANOCHAT_EMBEDDING_FWD_SRC, CUDA_NANOCHAT_FILL_STRIDED_SRC, CUDA_NANOCHAT_LERP_SCALAR_SRC,
    CUDA_NANOCHAT_LERP_TENSOR_SRC, CUDA_NANOCHAT_RMS_NORM_BWD_SRC, CUDA_NANOCHAT_TANH_BWD_SRC,
    CUDA_NANOCHAT_UNARY_BWD_SRC,
};
use crate::cuda::nvrtc::PtxCacheHit;
use crate::cuda::ops_dispatch::mock_math::{
    binary_from_code, elem_bytes_for_float_code, load_float_elem, read_f32_le, store_float_elem,
    unary_from_code, write_f32_le,
};
use crate::cuda::pool::CudaBuffer;
use crate::{BinaryOp, CrossEntropyOpts, ReductionMode, StorageBuffer, TensorView, UnaryOp};

#[path = "softcap.rs"]
mod softcap;

const BLOCK_1D: u32 = 256;
const MAX_GRID_X: usize = 65_535;
const MAX_RANK: usize = 8;

// ============================================================================
// Private Validation, Packing, & Buffer Helpers
// ============================================================================

enum CudaBufRef<'a> {
    Borrowed(&'a CudaBuffer),
    Owned(CudaBuffer),
}

impl CudaBufRef<'_> {
    #[inline]
    fn as_buf(&self) -> &CudaBuffer {
        match self {
            Self::Borrowed(b) => b,
            Self::Owned(b) => b,
        }
    }

    #[inline]
    fn device_ptr(&self) -> u64 {
        self.as_buf().device_ptr()
    }
}

#[inline]
fn arg_ptr<T>(val: &mut T) -> *mut c_void {
    (val as *mut T).cast::<c_void>()
}

#[inline]
fn checked_u32(val: usize, op: &str, name: &str) -> FireResult<u32> {
    u32::try_from(val)
        .map_err(|_| FireError::InvalidArgument(format!("{op}: {name} ({val}) overflows u32")))
}

#[inline]
fn checked_u64(val: usize, op: &str, name: &str) -> FireResult<u64> {
    u64::try_from(val)
        .map_err(|_| FireError::InvalidArgument(format!("{op}: {name} ({val}) overflows u64")))
}

#[inline]
fn checked_i64_from_isize(val: isize, op: &str, name: &str) -> FireResult<i64> {
    i64::try_from(val)
        .map_err(|_| FireError::InvalidArgument(format!("{op}: {name} ({val}) overflows i64")))
}

#[inline]
fn checked_elem_bytes(count: usize, elem_bytes: usize, op: &str, label: &str) -> FireResult<usize> {
    count.checked_mul(elem_bytes).ok_or_else(|| {
        FireError::InvalidArgument(format!(
            "{op}: byte size overflow for {label} ({count} * {elem_bytes})"
        ))
    })
}

#[inline]
fn checked_range_bytes(
    offset: usize,
    count: usize,
    elem_bytes: usize,
    op: &str,
    label: &str,
) -> FireResult<usize> {
    let end = offset.checked_add(count).ok_or_else(|| {
        FireError::InvalidArgument(format!(
            "{op}: element offset+count overflow for {label} ({offset} + {count})"
        ))
    })?;
    checked_elem_bytes(end, elem_bytes, op, label)
}

#[inline]
fn grid_1d_strided(total: usize, op: &str) -> FireResult<[u32; 3]> {
    let bx = usize::try_from(BLOCK_1D)
        .map_err(|_| FireError::InvalidArgument(format!("{op}: invalid block size")))?;
    let blocks = total.div_ceil(bx).clamp(1, MAX_GRID_X);
    let gx = u32::try_from(blocks).map_err(|_| {
        FireError::InvalidArgument(format!("{op}: 1D grid dimension {blocks} overflows u32"))
    })?;
    Ok([gx, 1, 1])
}

#[inline]
fn grid_rows_strided(rows: usize, op: &str) -> FireResult<[u32; 3]> {
    let blocks = rows.clamp(1, MAX_GRID_X);
    let gx = u32::try_from(blocks).map_err(|_| {
        FireError::InvalidArgument(format!("{op}: row grid dimension {blocks} overflows u32"))
    })?;
    Ok([gx, 1, 1])
}

#[inline]
fn ensure_buf_capacity(
    buf: &CudaBuffer,
    required_bytes: usize,
    op: &str,
    label: &str,
) -> FireResult<()> {
    if buf.len() < required_bytes {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: buffer '{label}' too small: got {} bytes, need at least {required_bytes} bytes",
            buf.len()
        )));
    }
    if required_bytes > 0 && buf.device_ptr() == 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op}: buffer '{label}' has null device pointer for {required_bytes} required bytes"
        )));
    }
    Ok(())
}

fn checked_shape_numel(dims: &[usize], op: &str) -> FireResult<usize> {
    dims.iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| {
            FireError::InvalidArgument(format!("{op}: output shape numel overflows usize"))
        })
}

fn validate_signed_strided_bounds(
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

fn usize_strides_to_isize(strides: &[usize], op: &str, label: &str) -> FireResult<Vec<isize>> {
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

fn pack_broadcast2_meta(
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

fn pack_broadcast3_meta(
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

fn pack_strided1_meta(dims: &[usize], strides: &[isize], op: &str) -> FireResult<Strided1Meta> {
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
fn index_is_i64(dtype: DType, op: &str, label: &str) -> FireResult<i32> {
    match dtype {
        DType::I32 => Ok(0),
        DType::I64 => Ok(1),
        other => Err(FireError::DTypeMismatch(format!(
            "{op}: '{label}' must have dtype I32 or I64, got {other}"
        ))),
    }
}

fn read_err_flag(err_buf: &CudaBuffer) -> FireResult<bool> {
    let raw = err_buf.read_to_host_bytes()?;
    Ok(raw.len() >= 4 && u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) != 0)
}

// ============================================================================
// NanoChat `CudaContext` Launchers & Dispatch Methods
// ============================================================================

impl super::CudaContext {
    #[inline]
    fn ensure_pool_nc(&self, buf: &CudaBuffer, op: &str, label: &str) -> FireResult<()> {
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
    fn require_cuda_buf_nc<'a>(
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

    fn ensure_contiguous_cuda_nc<'a>(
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

    fn cast_f32_buf_on_device_nc(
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

    // ------------------------------------------------------------------------
    // 1. Broadcast Binary (`launch_binary_broadcast`, `run_binary_broadcast`)
    // ------------------------------------------------------------------------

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

    // ------------------------------------------------------------------------
    // 2. Broadcast Lerp (`lerp_scalar`, `lerp_tensor`)
    // ------------------------------------------------------------------------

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

    /// Updates separate dense CUDA FP32 parameter and moment buffers in a single kernel.
    pub(crate) fn launch_adamw_f32_step(
        &self,
        param: &mut CudaBuffer,
        grad: &CudaBuffer,
        first: &mut CudaBuffer,
        second: &mut CudaBuffer,
        numel: usize,
        coefficients: [f32; 6],
    ) -> FireResult<PtxCacheHit> {
        const OP: &str = "CudaContext::launch_adamw_f32_step";
        let required = checked_elem_bytes(numel, DType::F32.byte_size(), OP, "numel")?;
        for (buf, label) in [
            (&*param, "param"),
            (grad, "grad"),
            (&*first, "first"),
            (&*second, "second"),
        ] {
            self.ensure_pool_nc(buf, OP, label)?;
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
        ];
        // SAFETY: The four disjoint buffers belong to this pool and hold `numel` FP32 values.
        // Arguments match `fire_cuda_adamw_f32_step`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_adamw_f32_step",
                CUDA_NANOCHAT_ADAMW_F32_SRC,
                &[],
                grid_1d_strided(numel, OP)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )
        }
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

    // ------------------------------------------------------------------------
    // 3. Clamp Forward & Backward (`run_clamp`, `run_clamp_backward`)
    // ------------------------------------------------------------------------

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

    // ------------------------------------------------------------------------
    // 4. Fused Extended Cross-Entropy Forward, Backward, & Valid Target Count
    // ------------------------------------------------------------------------

    fn count_valid_targets_contig(
        &self,
        t_buf: &CudaBuffer,
        t_off_sz: usize,
        numel: usize,
        ignore_index: i64,
        mut idx_is_i64: i32,
    ) -> FireResult<usize> {
        const OP: &str = "CudaContext::run_count_valid_targets";
        let count_buf = self.pool.alloc_zeroed(8)?;
        let blocks = numel.div_ceil(BLOCK_1D as usize).clamp(1, 1024);
        let grid = [checked_u32(blocks, OP, "grid_x")?, 1, 1];

        let mut t_ptr = t_buf.device_ptr();
        let mut out_ptr = count_buf.device_ptr();
        let mut t_off = checked_u64(t_off_sz, OP, "t_off")?;
        let mut n_u64 = checked_u64(numel, OP, "n")?;
        let mut vocab_u64 = 0u64;
        let mut ign = ignore_index;

        let mut args = [
            arg_ptr(&mut t_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut t_off),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut vocab_u64),
            arg_ptr(&mut ign),
            arg_ptr(&mut idx_is_i64),
        ];
        // SAFETY: All buffers belong to `self.pool` with validated capacities; `args` matches
        // `fire_cuda_count_valid_targets` in `CUDA_NANOCHAT_COUNT_VALID_TARGETS_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_count_valid_targets",
                CUDA_NANOCHAT_COUNT_VALID_TARGETS_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        let raw = count_buf.read_to_host_bytes()?;
        if raw.len() < 8 {
            return Err(FireError::BackendError(format!(
                "{OP}: short counter readback ({} bytes, expected 8)",
                raw.len()
            )));
        }
        let count = u64::from_le_bytes([
            raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
        ]);
        usize::try_from(count).map_err(|_| {
            FireError::InvalidArgument(format!("{OP}: valid target count {count} overflows usize"))
        })
    }

    /// Counts elements in `I32`/`I64` `targets` not equal to `ignore_index` on CUDA, reading back
    /// only a single 8-byte `u64` counter.
    pub fn run_count_valid_targets(
        &self,
        targets: TensorView<'_>,
        ignore_index: i64,
    ) -> FireResult<usize> {
        const OP: &str = "CudaContext::run_count_valid_targets";
        let idx_is_i64 = index_is_i64(targets.dtype, OP, "targets")?;
        let numel = targets.shape.checked_numel()?;
        let _ = self.require_cuda_buf_nc(&targets, OP, "targets")?;
        if numel == 0 {
            return Ok(0);
        }
        let (t_ref, t_off_sz) = self.ensure_contiguous_cuda_nc(targets, OP, "targets")?;
        self.count_valid_targets_contig(t_ref.as_buf(), t_off_sz, numel, ignore_index, idx_is_i64)
    }

    /// Runs extended cross-entropy forward (`ignore_index`, `label_smoothing`,
    /// `ReductionMode::{None, Mean, Sum}`) natively on CUDA (`F32`/`F16`/`BF16`, `I32`/`I64`
    /// targets) with on-device reduction and atomic bounds checking.
    pub fn run_cross_entropy_ext(
        &self,
        logits: TensorView<'_>,
        targets: TensorView<'_>,
        opts: CrossEntropyOpts,
    ) -> FireResult<(Shape, CudaBuffer)> {
        const OP: &str = "CudaContext::run_cross_entropy_ext";
        let (n, v) = validate_cross_entropy_ext(&logits, &targets, opts)?;
        let mut dtype_code = cuda_nanochat_float_dtype_code(logits.dtype)?;
        let mut idx_is_i64 = index_is_i64(targets.dtype, OP, "targets")?;
        let _ = self.require_cuda_buf_nc(&logits, OP, "logits")?;
        let _ = self.require_cuda_buf_nc(&targets, OP, "targets")?;

        let out_shape = match opts.reduction {
            ReductionMode::None => Shape::new(&[n]),
            ReductionMode::Mean | ReductionMode::Sum => Shape::scalar(),
        };
        let elem_bytes = logits.dtype.byte_size();
        if n == 0 {
            return match opts.reduction {
                ReductionMode::None => Ok((out_shape, self.pool.alloc_zeroed(0)?)),
                ReductionMode::Sum => Ok((out_shape, self.pool.alloc_zeroed(elem_bytes)?)),
                ReductionMode::Mean => {
                    let mut nan_bytes = [0u8; 4];
                    write_float_at(&mut nan_bytes[..elem_bytes], logits.dtype, 0, f32::NAN)?;
                    Ok((
                        out_shape,
                        self.pool.alloc_from_bytes(&nan_bytes[..elem_bytes])?,
                    ))
                }
            };
        }

        let (l_ref, l_off_sz) = self.ensure_contiguous_cuda_nc(logits, OP, "logits")?;
        let (t_ref, t_off_sz) = self.ensure_contiguous_cuda_nc(targets, OP, "targets")?;

        let row_loss = self
            .pool
            .alloc_uninit(checked_elem_bytes(n, 4, OP, "row_loss")?)?;
        let row_valid = self
            .pool
            .alloc_uninit(checked_elem_bytes(n, 4, OP, "row_valid")?)?;
        let err_flag = self.pool.alloc_zeroed(4)?;

        let grid = grid_rows_strided(n, OP)?;
        let mut l_ptr = l_ref.device_ptr();
        let mut t_ptr = t_ref.device_ptr();
        let mut rl_ptr = row_loss.device_ptr();
        let mut rv_ptr = row_valid.device_ptr();
        let mut err_ptr = err_flag.device_ptr();
        let mut l_off = checked_u64(l_off_sz, OP, "l_off")?;
        let mut t_off = checked_u64(t_off_sz, OP, "t_off")?;
        let mut rows_u64 = checked_u64(n, OP, "rows")?;
        let mut vocab_u64 = checked_u64(v, OP, "vocab")?;
        let mut ign = opts.ignore_index;
        let mut smooth = opts.label_smoothing;

        let mut args = [
            arg_ptr(&mut l_ptr),
            arg_ptr(&mut t_ptr),
            arg_ptr(&mut rl_ptr),
            arg_ptr(&mut rv_ptr),
            arg_ptr(&mut err_ptr),
            arg_ptr(&mut l_off),
            arg_ptr(&mut t_off),
            arg_ptr(&mut rows_u64),
            arg_ptr(&mut vocab_u64),
            arg_ptr(&mut ign),
            arg_ptr(&mut smooth),
            arg_ptr(&mut idx_is_i64),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: All buffers belong to `self.pool` with validated capacities; `args` matches
        // `fire_cuda_ce_ext_fwd` in `CUDA_NANOCHAT_CE_EXT_FWD_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_ce_ext_fwd",
                CUDA_NANOCHAT_CE_EXT_FWD_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if read_err_flag(&err_flag)? {
            return Err(FireError::OutOfBounds(format!(
                "cross_entropy_ext target out of bounds for vocab size {v}"
            )));
        }

        match opts.reduction {
            ReductionMode::None => {
                let out = self.cast_f32_buf_on_device_nc(row_loss, n, logits.dtype)?;
                Ok((out_shape, out))
            }
            ReductionMode::Mean | ReductionMode::Sum => {
                let out = self.pool.alloc_uninit(elem_bytes)?;
                let mut out_ptr = out.device_ptr();
                let mut is_mean = u32::from(opts.reduction == ReductionMode::Mean);
                let mut fin_args = [
                    arg_ptr(&mut rl_ptr),
                    arg_ptr(&mut rv_ptr),
                    arg_ptr(&mut out_ptr),
                    arg_ptr(&mut rows_u64),
                    arg_ptr(&mut is_mean),
                    arg_ptr(&mut dtype_code),
                ];
                // SAFETY: `row_loss`, `row_valid`, and `out` belong to `self.pool` with validated
                // capacities; `fin_args` matches `fire_cuda_ce_reduce_finalize`.
                unsafe {
                    self.launch_cached_kernel(
                        "fire_cuda_ce_reduce_finalize",
                        CUDA_NANOCHAT_CE_REDUCE_FINALIZE_SRC,
                        &[],
                        [1, 1, 1],
                        [BLOCK_1D, 1, 1],
                        0,
                        &mut fin_args,
                    )?;
                }
                Ok((out_shape, out))
            }
        }
    }

    /// Runs extended cross-entropy backward wrt `logits` natively on CUDA (`scale = 1.0`).
    pub fn run_cross_entropy_ext_backward(
        &self,
        grad_out: TensorView<'_>,
        logits: TensorView<'_>,
        targets: TensorView<'_>,
        opts: CrossEntropyOpts,
    ) -> FireResult<CudaBuffer> {
        self.run_cross_entropy_ext_backward_scaled(grad_out, logits, targets, opts, 1.0)
    }

    /// Runs extended cross-entropy backward wrt `logits` natively on CUDA with an extra `f32`
    /// `scale` multiplier applied in `f32` op-math (`F32`/`F16`/`BF16`, `I32`/`I64` targets).
    pub fn run_cross_entropy_ext_backward_scaled(
        &self,
        grad_out: TensorView<'_>,
        logits: TensorView<'_>,
        targets: TensorView<'_>,
        opts: CrossEntropyOpts,
        scale: f32,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_cross_entropy_ext_backward_scaled";
        let (n, v) = validate_cross_entropy_ext_backward(&grad_out, &logits, &targets, opts)?;
        let dtype_code = cuda_nanochat_float_dtype_code(logits.dtype)?;
        let idx_is_i64 = index_is_i64(targets.dtype, OP, "targets")?;
        let _ = self.require_cuda_buf_nc(&grad_out, OP, "grad_out")?;
        let _ = self.require_cuda_buf_nc(&logits, OP, "logits")?;
        let _ = self.require_cuda_buf_nc(&targets, OP, "targets")?;

        let out_elems = n
            .checked_mul(v)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: n*v overflow")))?;
        let out_bytes = checked_elem_bytes(out_elems, logits.dtype.byte_size(), OP, "grad_logits")?;
        if n == 0 {
            return self.pool.alloc_zeroed(0);
        }

        let (go_ref, go_off_sz) = self.ensure_contiguous_cuda_nc(grad_out, OP, "grad_out")?;
        let (l_ref, l_off_sz) = self.ensure_contiguous_cuda_nc(logits, OP, "logits")?;
        let (t_ref, t_off_sz) = self.ensure_contiguous_cuda_nc(targets, OP, "targets")?;

        let valid_count_buf: Option<CudaBuffer> = if opts.reduction == ReductionMode::Mean {
            let count_buf = self.pool.alloc_zeroed(8)?;
            let c_grid = grid_1d_strided(n, OP)?;
            let mut t_ptr_c = t_ref.device_ptr();
            let mut c_out_ptr = count_buf.device_ptr();
            let mut t_off_c = checked_u64(t_off_sz, OP, "t_off")?;
            let mut n_u64_c = checked_u64(n, OP, "n")?;
            let mut vocab_u64_c = checked_u64(v, OP, "vocab")?;
            let mut ign_c = opts.ignore_index;
            let mut is_i64_c = idx_is_i64;
            let mut c_args = [
                arg_ptr(&mut t_ptr_c),
                arg_ptr(&mut c_out_ptr),
                arg_ptr(&mut t_off_c),
                arg_ptr(&mut n_u64_c),
                arg_ptr(&mut vocab_u64_c),
                arg_ptr(&mut ign_c),
                arg_ptr(&mut is_i64_c),
            ];
            // SAFETY: Validated pool buffers; `c_args` matches `fire_cuda_count_valid_targets`.
            unsafe {
                self.launch_cached_kernel(
                    "fire_cuda_count_valid_targets",
                    CUDA_NANOCHAT_COUNT_VALID_TARGETS_SRC,
                    &[],
                    c_grid,
                    [BLOCK_1D, 1, 1],
                    0,
                    &mut c_args,
                )?;
            }
            Some(count_buf)
        } else {
            None
        };

        let mut grad_logits = self.pool.alloc_uninit(out_bytes)?;
        let red_mode: u32 = match opts.reduction {
            ReductionMode::None => 0,
            ReductionMode::Mean => 1,
            ReductionMode::Sum => 2,
        };
        let _ = self.launch_ce_ext_bwd_p3(
            go_ref.as_buf(),
            go_off_sz,
            l_ref.as_buf(),
            l_off_sz,
            t_ref.as_buf(),
            t_off_sz,
            valid_count_buf.as_ref(),
            &mut grad_logits,
            n,
            v,
            opts.ignore_index,
            opts.label_smoothing,
            scale,
            red_mode,
            idx_is_i64,
            dtype_code,
        )?;
        Ok(grad_logits)
    }

    // ------------------------------------------------------------------------
    // 5. Fused RMSNorm Backward (`run_rms_norm_backward`)
    // ------------------------------------------------------------------------

    /// Runs fused shared-memory `RMSNorm` backward on CUDA (`F32`/`F16`/`BF16`), returning
    /// `(grad_x, Option<grad_weight>)` with on-device `F32 -> dtype` cast for `grad_weight`.
    pub fn run_rms_norm_backward(
        &self,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
        weight: Option<TensorView<'_>>,
        eps: f32,
    ) -> FireResult<(CudaBuffer, Option<CudaBuffer>)> {
        const OP: &str = "CudaContext::run_rms_norm_backward";
        let dim = validate_rms_norm_backward(&grad_out, &x, weight.as_ref())?;
        let mut dtype_code = cuda_nanochat_float_dtype_code(x.dtype)?;
        let _ = self.require_cuda_buf_nc(&grad_out, OP, "grad_out")?;
        let _ = self.require_cuda_buf_nc(&x, OP, "x")?;
        if let Some(w) = weight.as_ref() {
            let _ = self.require_cuda_buf_nc(w, OP, "weight")?;
        }

        let numel = x.shape.checked_numel()?;
        let elem_bytes = x.dtype.byte_size();
        if numel == 0 || dim == 0 {
            let grad_x = self
                .pool
                .alloc_zeroed(checked_elem_bytes(numel, elem_bytes, OP, "grad_x")?)?;
            let grad_w = match weight {
                Some(_) => Some(self.pool.alloc_zeroed(checked_elem_bytes(
                    dim,
                    elem_bytes,
                    OP,
                    "grad_weight",
                )?)?),
                None => None,
            };
            return Ok((grad_x, grad_w));
        }

        let rows = numel / dim;
        let (go_ref, go_off_sz) = self.ensure_contiguous_cuda_nc(grad_out, OP, "grad_out")?;
        let (x_ref, x_off_sz) = self.ensure_contiguous_cuda_nc(x, OP, "x")?;
        let (w_ref, w_off_sz) = match weight {
            Some(wv) => {
                let (r, off) = self.ensure_contiguous_cuda_nc(wv, OP, "weight")?;
                (Some(r), off)
            }
            None => (None, 0usize),
        };

        let grad_x = self
            .pool
            .alloc_uninit(checked_elem_bytes(numel, elem_bytes, OP, "grad_x")?)?;
        let grad_w_f32 = match weight {
            Some(_) => {
                Some(
                    self.pool
                        .alloc_zeroed(checked_elem_bytes(dim, 4, OP, "grad_w_f32")?)?,
                )
            }
            None => None,
        };

        let mut go_ptr = go_ref.device_ptr();
        let mut x_ptr = x_ref.device_ptr();
        let mut w_ptr = w_ref.as_ref().map_or(0u64, CudaBufRef::device_ptr);
        let mut gx_ptr = grad_x.device_ptr();
        let mut gw_ptr = grad_w_f32.as_ref().map_or(0u64, CudaBuffer::device_ptr);
        let mut go_off = checked_u64(go_off_sz, OP, "go_off")?;
        let mut x_off = checked_u64(x_off_sz, OP, "x_off")?;
        let mut w_off = checked_u64(w_off_sz, OP, "w_off")?;
        let mut rows_u64 = checked_u64(rows, OP, "rows")?;
        let mut dim_u64 = checked_u64(dim, OP, "dim")?;
        let mut eps_f32 = eps;
        let mut has_weight = i32::from(weight.is_some());

        // Each warp loads four adjacent columns per lane. Use the existing
        // scalar kernel for unaligned narrow views and weighted RMSNorm.
        let vector_bytes = (4 * elem_bytes) as u64;
        let specialized = dim == 128
            && weight.is_none()
            && matches!(x.dtype, DType::F16 | DType::F32)
            && (go_off_sz | x_off_sz) & 3 == 0
            && (go_ptr | x_ptr | gx_ptr) % vector_bytes == 0
            && std::env::var_os("FIRE_CUDA_RMS128_BWD").as_deref() != Some(std::ffi::OsStr::new("0"));
        let (kernel, blocks) = if specialized {
            ("fire_cuda_rms_norm_bwd128", rows.div_ceil((BLOCK_1D / 32) as usize))
        } else {
            ("fire_cuda_rms_norm_bwd", rows)
        };
        let grid = grid_rows_strided(blocks, OP)?;
        let mut args = [
            arg_ptr(&mut go_ptr),
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut w_ptr),
            arg_ptr(&mut gx_ptr),
            arg_ptr(&mut gw_ptr),
            arg_ptr(&mut go_off),
            arg_ptr(&mut x_off),
            arg_ptr(&mut w_off),
            arg_ptr(&mut rows_u64),
            arg_ptr(&mut dim_u64),
            arg_ptr(&mut eps_f32),
            arg_ptr(&mut has_weight),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: All non-null buffers belong to `self.pool` with validated capacities; `weight`
        // and `grad_w_f32` are only dereferenced when `has_weight != 0`; `args` matches
        // both kernels in `CUDA_NANOCHAT_RMS_NORM_BWD_SRC`.
        unsafe {
            self.launch_cached_kernel(
                kernel,
                CUDA_NANOCHAT_RMS_NORM_BWD_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        let grad_w = match grad_w_f32 {
            Some(buf_f32) => Some(self.cast_f32_buf_on_device_nc(buf_f32, dim, x.dtype)?),
            None => None,
        };
        Ok((grad_x, grad_w))
    }

    // ------------------------------------------------------------------------
    // 6. Analytical Unary Backward (`launch_unary_bwd`, `run_unary_backward`)
    // ------------------------------------------------------------------------

    /// Launches `fire_cuda_unary_bwd` over `n` contiguous elements for any of the 32 [`UnaryOp`]
    /// variants across `F32`/`F16`/`BF16`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_unary_bwd(
        &self,
        grad_out: &CudaBuffer,
        x: &CudaBuffer,
        out: &mut CudaBuffer,
        go_offset: usize,
        x_offset: usize,
        n: usize,
        op: UnaryOp,
        dtype: DType,
    ) -> FireResult<PtxCacheHit> {
        const OP: &str = "CudaContext::launch_unary_bwd";
        self.ensure_pool_nc(grad_out, OP, "grad_out")?;
        self.ensure_pool_nc(x, OP, "x")?;
        self.ensure_pool_nc(out, OP, "out")?;
        let mut dtype_code = cuda_nanochat_float_dtype_code(dtype)?;
        let elem_bytes = dtype.byte_size();
        ensure_buf_capacity(
            grad_out,
            checked_range_bytes(go_offset, n, elem_bytes, OP, "grad_out")?,
            OP,
            "grad_out",
        )?;
        ensure_buf_capacity(
            x,
            checked_range_bytes(x_offset, n, elem_bytes, OP, "x")?,
            OP,
            "x",
        )?;
        ensure_buf_capacity(
            out,
            checked_elem_bytes(n, elem_bytes, OP, "out")?,
            OP,
            "out",
        )?;
        if n == 0 {
            return Ok(PtxCacheHit::Memory);
        }

        let grid = grid_1d_strided(n, OP)?;
        let mut go_ptr = grad_out.device_ptr();
        let mut x_ptr = x.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut go_off = checked_u64(go_offset, OP, "go_offset")?;
        let mut x_off = checked_u64(x_offset, OP, "x_offset")?;
        let mut n_u64 = checked_u64(n, OP, "n")?;
        let mut op_code = cuda_unary_op_code(op);

        let mut args = [
            arg_ptr(&mut go_ptr),
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut go_off),
            arg_ptr(&mut x_off),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut op_code),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: All buffers belong to `self.pool` with validated capacities; `args` matches
        // `fire_cuda_unary_bwd` in `CUDA_NANOCHAT_UNARY_BWD_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_unary_bwd",
                CUDA_NANOCHAT_UNARY_BWD_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )
        }
    }

    pub(crate) fn run_residual_rms768(
        &self,
        x: TensorView<'_>,
        branch: TensorView<'_>,
        mut eps: f32,
        scales: Option<[TensorView<'_>; 2]>,
    ) -> FireResult<(CudaBuffer, CudaBuffer)> {
        const OP: &str = "residual_rms768";
        if x.dtype != DType::F32 || !matches!(branch.dtype, DType::F16 | DType::F32) {
            return Err(FireError::DTypeMismatch("expected FP32 residual and FP16/FP32 branch".into()));
        }
        if x.shape != branch.shape || x.shape.dims().last() != Some(&768) {
            return Err(FireError::ShapeMismatch("expected matching [..., 768] inputs".into()));
        }
        let n = x.shape.checked_numel()?;
        let mut coefficients = [0u64; 2];
        if let Some(scales) = scales {
            if branch.dtype != DType::F32 {
                return Err(FireError::DTypeMismatch("weighted residual requires FP32 inputs".into()));
            }
            for (ptr, view) in coefficients.iter_mut().zip(scales) {
                if view.dtype != DType::F32 {
                    return Err(FireError::DTypeMismatch("expected FP32 scale".into()));
                }
                if !view.shape.dims().is_empty() {
                    return Err(FireError::ShapeMismatch("expected scalar scale".into()));
                }
                let buf = self.require_cuda_buf_nc(&view, OP, "scale")?;
                let end = checked_range_bytes(view.offset, 1, 4, OP, "scale")?;
                ensure_buf_capacity(buf, end, OP, "scale")?;
                *ptr = buf.device_ptr().checked_add(checked_u64(end - 4, OP, "scale")?)
                    .ok_or_else(|| FireError::InvalidArgument("scale pointer overflow".into()))?;
            }
        }
        let [mut sx, mut sb] = coefficients;
        let mut dtype = cuda_nanochat_float_dtype_code(branch.dtype)?;
        let (a, ao) = self.ensure_contiguous_cuda_nc(x, OP, "x")?;
        let (b, bo) = self.ensure_contiguous_cuda_nc(branch, OP, "branch")?;
        let residual = self.pool.alloc_uninit(checked_elem_bytes(n, 4, OP, "residual")?)?;
        let normalized = self.pool.alloc_uninit(checked_elem_bytes(n, 2, OP, "normalized")?)?;
        if n == 0 {
            return Ok((residual, normalized));
        }
        let mut ap = a.as_buf().device_ptr();
        let mut bp = b.as_buf().device_ptr();
        let mut rp = residual.device_ptr();
        let mut yp = normalized.device_ptr();
        let mut xo = checked_u64(ao, OP, "x offset")?;
        let mut bo = checked_u64(bo, OP, "branch offset")?;
        let mut rows = checked_u64(n / 768, OP, "rows")?;
        let mut args = [
            arg_ptr(&mut ap),
            arg_ptr(&mut bp),
            arg_ptr(&mut rp),
            arg_ptr(&mut yp),
            arg_ptr(&mut xo),
            arg_ptr(&mut bo),
            arg_ptr(&mut rows),
            arg_ptr(&mut dtype),
            arg_ptr(&mut eps),
            arg_ptr(&mut sx),
            arg_ptr(&mut sb),
        ];
        // SAFETY: both input ranges validated above, each block writes one complete row at a time.
        unsafe {
            self.launch_cached_kernel(
                "fire_residual_rms768",
                crate::cuda::kernels_nanochat::CUDA_RESIDUAL_RMS768_SRC,
                &[],
                grid_rows_strided(n / 768, OP)?,
                [256, 1, 1],
                0,
                &mut args,
            )?;
        }
        Ok((residual, normalized))
    }

    pub(crate) fn run_mlp_residual4(
        &self,
        stream: TensorView<'_>,
        projection: Option<TensorView<'_>>,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "mlp_residual4";
        let dtype = projection.map_or(DType::F16, |p| p.dtype);
        if stream.dtype != DType::F32 || !matches!(dtype, DType::F16 | DType::F32) {
            return Err(FireError::DTypeMismatch("expected FP32 stream and FP16 or FP32 projection".into()));
        }
        if projection.is_some_and(|p| p.shape != stream.shape) {
            return Err(FireError::ShapeMismatch("MLP projection must match residual".into()));
        }
        let n = stream.shape.checked_numel()?;
        let (s, so) = self.ensure_contiguous_cuda_nc(stream, OP, "stream")?;
        let p = projection.map(|v| self.ensure_contiguous_cuda_nc(v, OP, "projection")).transpose()?;
        let bytes = if p.is_some() { 4 } else { 2 };
        let out = self.pool.alloc_uninit(checked_elem_bytes(n, bytes, OP, "out")?)?;
        if n == 0 {
            return Ok(out);
        }
        let mut sp = s.as_buf().device_ptr();
        let (mut pp, po) = p.as_ref().map_or((0, 0), |(b, off)| (b.as_buf().device_ptr(), *off));
        let mut dst = out.device_ptr();
        let mut so = checked_u64(so, OP, "stream offset")?;
        let mut po = checked_u64(po, OP, "projection offset")?;
        let mut count = checked_u64(n, OP, "n")?;
        let mut projection_dtype = cuda_nanochat_float_dtype_code(dtype)?;
        let mut args = [arg_ptr(&mut sp), arg_ptr(&mut pp), arg_ptr(&mut dst),
                        arg_ptr(&mut so), arg_ptr(&mut po), arg_ptr(&mut count),
                        arg_ptr(&mut projection_dtype)];
        // SAFETY: checked contiguous views, null pp selects FP16 gradient output.
        unsafe {
            self.launch_cached_kernel(
                "fire_mlp_residual4", crate::cuda::kernels_nanochat::CUDA_MLP_RESIDUAL_SRC,
                &[], grid_1d_strided(n, OP)?, [BLOCK_1D, 1, 1], 0, &mut args,
            )?;
        }
        Ok(out)
    }

    pub(crate) fn run_scaled_relu2(
        &self,
        x: TensorView<'_>,
        grad: Option<TensorView<'_>>,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "scaled_relu2";
        if x.dtype != DType::F16 || grad.is_some_and(|g| g.dtype != x.dtype) {
            return Err(FireError::DTypeMismatch("scaled_relu2 requires FP16".into()));
        }
        if grad.is_some_and(|g| g.shape != x.shape) {
            return Err(FireError::ShapeMismatch("scaled_relu2 gradient shape".into()));
        }
        let n = x.shape.checked_numel()?;
        let (input, offset) = self.ensure_contiguous_cuda_nc(x, OP, "x")?;
        let upstream = grad
            .map(|g| self.ensure_contiguous_cuda_nc(g, OP, "grad"))
            .transpose()?;
        if n == 0 {
            return self.pool.alloc_zeroed(0);
        }
        let out = self.pool.alloc_uninit(checked_elem_bytes(n, 2, OP, "out")?)?;
        let mut xp = input.as_buf().device_ptr();
        let (mut gp, grad_offset) = upstream
            .as_ref()
            .map_or((0, 0), |(buf, off)| (buf.as_buf().device_ptr(), *off));
        let mut yp = out.device_ptr();
        let mut xo = checked_u64(offset, OP, "offset")?;
        let mut go = checked_u64(grad_offset, OP, "grad_offset")?;
        let mut count = checked_u64(n, OP, "n")?;
        let mut args = [
            arg_ptr(&mut xp),
            arg_ptr(&mut gp),
            arg_ptr(&mut yp),
            arg_ptr(&mut xo),
            arg_ptr(&mut go),
            arg_ptr(&mut count),
        ];
        // SAFETY: contiguous views have checked capacities and offsets. Null gp selects forward.
        unsafe {
            self.launch_cached_kernel(
                "fire_scaled_relu2",
                crate::cuda::kernels_nanochat::CUDA_SCALED_RELU2_SRC,
                &[],
                grid_1d_strided(n, OP)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        Ok(out)
    }

    /// Runs analytical unary backward for any [`UnaryOp`] natively on CUDA (`F32`/`F16`/`BF16`),
    /// materializing strided inputs via `run_contiguous_copy`.
    pub fn run_unary_backward(
        &self,
        op: UnaryOp,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_unary_backward";
        let _ = cuda_nanochat_float_dtype_code(x.dtype)?;
        if grad_out.dtype != x.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "unary_backward dtype mismatch: grad_out={} vs x={}",
                grad_out.dtype, x.dtype
            )));
        }
        if grad_out.shape != x.shape {
            return Err(FireError::ShapeMismatch(format!(
                "unary_backward shape mismatch: grad_out={} vs x={}",
                grad_out.shape, x.shape
            )));
        }

        let numel = x.shape.checked_numel()?;
        let out_bytes = checked_elem_bytes(numel, x.dtype.byte_size(), OP, "out")?;
        let _ = self.require_cuda_buf_nc(&grad_out, OP, "grad_out")?;
        let _ = self.require_cuda_buf_nc(&x, OP, "x")?;
        if numel == 0 {
            return self.pool.alloc_zeroed(0);
        }
        if matches!(
            op,
            UnaryOp::Floor | UnaryOp::Ceil | UnaryOp::Round | UnaryOp::Trunc | UnaryOp::Sign
        ) {
            return self.pool.alloc_zeroed(out_bytes);
        }

        let (go_ref, go_off_sz) = self.ensure_contiguous_cuda_nc(grad_out, OP, "grad_out")?;
        let (x_ref, x_off_sz) = self.ensure_contiguous_cuda_nc(x, OP, "x")?;
        let mut out = self.pool.alloc_uninit(out_bytes)?;
        self.launch_unary_bwd(
            go_ref.as_buf(),
            x_ref.as_buf(),
            &mut out,
            go_off_sz,
            x_off_sz,
            numel,
            op,
            x.dtype,
        )?;
        Ok(out)
    }

    /// Computes the FP32 tanh input gradient using the saved forward output.
    pub(crate) fn run_tanh_backward_from_output_f32(
        &self,
        grad_out: TensorView<'_>,
        output: TensorView<'_>,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_tanh_backward_from_output_f32";
        if grad_out.dtype != DType::F32 || output.dtype != DType::F32 {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: expected FP32 inputs"
            )));
        }
        if grad_out.shape != output.shape {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: input shapes differ"
            )));
        }
        let (grad, grad_offset) = self.ensure_contiguous_cuda_nc(grad_out, OP, "grad_out")?;
        let (output_ref, output_offset) = self.ensure_contiguous_cuda_nc(output, OP, "output")?;
        let n = output.shape.checked_numel()?;
        let grad_in = self
            .pool
            .alloc_uninit(checked_elem_bytes(n, 4, OP, "grad_in")?)?;
        if n == 0 {
            return Ok(grad_in);
        }
        let mut grad_ptr = grad.device_ptr();
        let mut output_ptr = output_ref.device_ptr();
        let mut grad_in_ptr = grad_in.device_ptr();
        let mut grad_offset = checked_u64(grad_offset, OP, "grad_offset")?;
        let mut output_offset = checked_u64(output_offset, OP, "output_offset")?;
        let mut elements = checked_u64(n, OP, "n")?;
        let mut args = [
            arg_ptr(&mut grad_ptr),
            arg_ptr(&mut output_ptr),
            arg_ptr(&mut grad_in_ptr),
            arg_ptr(&mut grad_offset),
            arg_ptr(&mut output_offset),
            arg_ptr(&mut elements),
        ];
        // SAFETY: Both inputs have validated pool buffers and ranges. `grad_in` owns a
        // fresh allocation for n elements and `args` matches the kernel signature.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_tanh_bwd_from_output_f32",
                CUDA_NANOCHAT_TANH_BWD_SRC,
                &[],
                grid_1d_strided(n, OP)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        Ok(grad_in)
    }

    // ------------------------------------------------------------------------
    // 7. Native Embedding Forward & Backward (`run_embedding`, `run_embedding_backward`)
    // ------------------------------------------------------------------------

    /// Runs async embedding lookup natively on CUDA (`F32`/`F16`/`BF16`, `I32`/`I64` indices),
    /// returning `(out_shape, out)`. Out-of-bounds indices write zero without host readback sync.
    pub fn run_embedding(
        &self,
        weight: TensorView<'_>,
        indices: TensorView<'_>,
    ) -> FireResult<(Shape, CudaBuffer)> {
        const OP: &str = "CudaContext::run_embedding";
        let (vocab, dim, out_shape) = validate_embedding(&weight, &indices)?;
        let _ = cuda_nanochat_float_dtype_code(weight.dtype)?;
        let mut idx_is_i64 = index_is_i64(indices.dtype, OP, "indices")?;
        let _ = self.require_cuda_buf_nc(&weight, OP, "weight")?;
        let _ = self.require_cuda_buf_nc(&indices, OP, "indices")?;

        let elem_bytes = weight.dtype.byte_size();
        let out_numel = out_shape.checked_numel()?;
        let out_bytes = checked_elem_bytes(out_numel, elem_bytes, OP, "out")?;
        let n_indices = indices.shape.checked_numel()?;
        if n_indices == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(out_bytes)?));
        }

        let (w_ref, w_off_sz) = self.ensure_contiguous_cuda_nc(weight, OP, "weight")?;
        let (i_ref, i_off_sz) = self.ensure_contiguous_cuda_nc(indices, OP, "indices")?;
        let out = self.pool.alloc_uninit(out_bytes)?;

        let work_items = if dim == 0 { n_indices } else { out_numel };
        let grid = grid_1d_strided(work_items, OP)?;
        let mut w_ptr = w_ref.device_ptr();
        let mut i_ptr = i_ref.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut err_ptr = 0u64;
        let mut w_off = checked_u64(w_off_sz, OP, "w_off")?;
        let mut idx_off = checked_u64(i_off_sz, OP, "idx_off")?;
        let mut n_idx_u64 = checked_u64(n_indices, OP, "num_indices")?;
        let mut vocab_u64 = checked_u64(vocab, OP, "vocab_size")?;
        let mut dim_u64 = checked_u64(dim, OP, "embed_dim")?;
        let mut eb_u32 = checked_u32(elem_bytes, OP, "elem_bytes")?;

        let mut args = [
            arg_ptr(&mut w_ptr),
            arg_ptr(&mut i_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut err_ptr),
            arg_ptr(&mut w_off),
            arg_ptr(&mut idx_off),
            arg_ptr(&mut n_idx_u64),
            arg_ptr(&mut vocab_u64),
            arg_ptr(&mut dim_u64),
            arg_ptr(&mut idx_is_i64),
            arg_ptr(&mut eb_u32),
        ];
        // SAFETY: All buffers belong to `self.pool` with validated capacities; `args` matches
        // `fire_cuda_embedding_fwd` in `CUDA_NANOCHAT_EMBEDDING_FWD_SRC` (`err_ptr == 0` disables
        // synchronous host readback, matching PyTorch CUDA async embedding semantics).
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_embedding_fwd",
                CUDA_NANOCHAT_EMBEDDING_FWD_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        Ok((out_shape, out))
    }

    /// Runs async atomic embedding backward natively on CUDA (`F32`/`F16`/`BF16`, `I32`/`I64`
    /// indices), accumulating into `F32` via hardware `atomicAdd` (avoiding `BF16`/`F16` gradient
    /// swamping on frequent tokens) and casting on-device when `dtype != F32`. Out-of-bounds
    /// indices are skipped without host readback sync.
    pub fn run_embedding_backward(
        &self,
        grad_out: TensorView<'_>,
        indices: TensorView<'_>,
        vocab_size: usize,
        embed_dim: usize,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_embedding_backward";
        let total_weight_elems =
            validate_embedding_backward(&grad_out, &indices, vocab_size, embed_dim)?;
        let mut dtype_code = cuda_nanochat_float_dtype_code(grad_out.dtype)?;
        let mut idx_is_i64 = index_is_i64(indices.dtype, OP, "indices")?;
        let _ = self.require_cuda_buf_nc(&grad_out, OP, "grad_out")?;
        let _ = self.require_cuda_buf_nc(&indices, OP, "indices")?;

        let n_indices = indices.shape.checked_numel()?;
        if n_indices == 0 {
            let out_bytes =
                checked_elem_bytes(total_weight_elems, grad_out.dtype.byte_size(), OP, "grad_w")?;
            return self.pool.alloc_zeroed(out_bytes);
        }

        let (go_ref, go_off_sz) = self.ensure_contiguous_cuda_nc(grad_out, OP, "grad_out")?;
        let (i_ref, i_off_sz) = self.ensure_contiguous_cuda_nc(indices, OP, "indices")?;

        let grad_w_f32 =
            self.pool
                .alloc_zeroed(checked_elem_bytes(total_weight_elems, 4, OP, "grad_w_f32")?)?;

        let work_items = if embed_dim == 0 {
            n_indices
        } else {
            n_indices.checked_mul(embed_dim).ok_or_else(|| {
                FireError::InvalidArgument(format!("{OP}: num_indices * embed_dim overflow"))
            })?
        };
        let grid = grid_1d_strided(work_items, OP)?;

        let mut go_ptr = go_ref.device_ptr();
        let mut i_ptr = i_ref.device_ptr();
        let mut gw_ptr = grad_w_f32.device_ptr();
        let mut err_ptr = 0u64;
        let mut go_off = checked_u64(go_off_sz, OP, "go_off")?;
        let mut idx_off = checked_u64(i_off_sz, OP, "idx_off")?;
        let mut n_idx_u64 = checked_u64(n_indices, OP, "num_indices")?;
        let mut vocab_u64 = checked_u64(vocab_size, OP, "vocab_size")?;
        let mut dim_u64 = checked_u64(embed_dim, OP, "embed_dim")?;

        let mut args = [
            arg_ptr(&mut go_ptr),
            arg_ptr(&mut i_ptr),
            arg_ptr(&mut gw_ptr),
            arg_ptr(&mut err_ptr),
            arg_ptr(&mut go_off),
            arg_ptr(&mut idx_off),
            arg_ptr(&mut n_idx_u64),
            arg_ptr(&mut vocab_u64),
            arg_ptr(&mut dim_u64),
            arg_ptr(&mut idx_is_i64),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: All buffers belong to `self.pool` with validated capacities; `args` matches
        // `fire_cuda_embedding_bwd` in `CUDA_NANOCHAT_EMBEDDING_BWD_SRC` (`err_ptr == 0` disables
        // synchronous host readback).
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_embedding_bwd",
                CUDA_NANOCHAT_EMBEDDING_BWD_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        self.cast_f32_buf_on_device_nc(grad_w_f32, total_weight_elems, grad_out.dtype)
    }

    // ------------------------------------------------------------------------
    // 8. Half-Split RoPE Forward & Backward (`run_apply_rope`, `run_apply_rope_backward`)
    // ------------------------------------------------------------------------

    fn run_apply_rope_impl(
        &self,
        input: TensorView<'_>,
        theta: f32,
        offset: usize,
        backward: bool,
    ) -> FireResult<CudaBuffer> {
        let op = if backward {
            "CudaContext::run_apply_rope_backward"
        } else {
            "CudaContext::run_apply_rope"
        };
        let mut dtype_code = cuda_nanochat_float_dtype_code(input.dtype)?;
        if input.shape.rank() != 4 {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: expects 4D input [B, H, T, D], got {}",
                input.shape
            )));
        }
        let dims = input.shape.dims();
        let (batch, heads, seq_len, head_dim) = (dims[0], dims[1], dims[2], dims[3]);
        if head_dim == 0 || !head_dim.is_multiple_of(2) {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: requires positive even head_dim D, got shape {}",
                input.shape
            )));
        }
        if !theta.is_finite() || theta <= 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "{op}: requires finite theta > 0, got {theta}"
            )));
        }
        let _ = offset.checked_add(seq_len).ok_or_else(|| {
            FireError::OutOfBounds(format!(
                "{op}: position overflow: offset={offset}, seq_len={seq_len}"
            ))
        })?;

        let _ = self.require_cuda_buf_nc(&input, op, "input")?;
        let numel = input.shape.checked_numel()?;
        let out_bytes = checked_elem_bytes(numel, input.dtype.byte_size(), op, "out")?;
        let out = self.pool.alloc_uninit(out_bytes)?;
        if numel == 0 {
            return Ok(out);
        }

        let (in_ref, in_off_sz) = self.ensure_contiguous_cuda_nc(input, op, "input")?;
        let bh_total = batch
            .checked_mul(heads)
            .ok_or_else(|| FireError::InvalidArgument(format!("{op}: B * H overflow")))?;
        let total_pairs = numel / 2;
        let grid = grid_1d_strided(total_pairs, op)?;

        let mut in_ptr = in_ref.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut in_off = checked_u64(in_off_sz, op, "in_off")?;
        let mut bh_u64 = checked_u64(bh_total, op, "bh_total")?;
        let mut seq_u64 = checked_u64(seq_len, op, "seq_len")?;
        let mut dim_u64 = checked_u64(head_dim, op, "head_dim")?;
        let mut pos_off = checked_u64(offset, op, "pos_offset")?;
        let mut theta_f32 = theta;

        let mut args = [
            arg_ptr(&mut in_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut in_off),
            arg_ptr(&mut bh_u64),
            arg_ptr(&mut seq_u64),
            arg_ptr(&mut dim_u64),
            arg_ptr(&mut pos_off),
            arg_ptr(&mut theta_f32),
            arg_ptr(&mut dtype_code),
        ];
        let (kname, ksrc) = if backward {
            ("fire_cuda_apply_rope_bwd", CUDA_NANOCHAT_APPLY_ROPE_BWD_SRC)
        } else {
            ("fire_cuda_apply_rope_fwd", CUDA_NANOCHAT_APPLY_ROPE_FWD_SRC)
        };
        // SAFETY: All buffers belong to `self.pool` with validated capacities; `args` matches
        // `fire_cuda_apply_rope_fwd` / `fire_cuda_apply_rope_bwd`.
        unsafe {
            self.launch_cached_kernel(kname, ksrc, &[], grid, [BLOCK_1D, 1, 1], 0, &mut args)?;
        }
        Ok(out)
    }

    /// Runs half-split Rotary Positional Embedding (RoPE) forward natively on CUDA for 4D
    /// `[B, H, T, D]` tensors (`F32`/`F16`/`BF16`).
    pub fn run_apply_rope(
        &self,
        x: TensorView<'_>,
        theta: f32,
        offset: usize,
    ) -> FireResult<CudaBuffer> {
        self.run_apply_rope_impl(x, theta, offset, false)
    }

    /// Runs half-split Rotary Positional Embedding (RoPE) backward natively on CUDA for 4D
    /// `[B, H, T, D]` tensors (`F32`/`F16`/`BF16`).
    pub fn run_apply_rope_backward(
        &self,
        grad_out: TensorView<'_>,
        theta: f32,
        offset: usize,
    ) -> FireResult<CudaBuffer> {
        self.run_apply_rope_impl(grad_out, theta, offset, true)
    }

    // ------------------------------------------------------------------------
    // 9. Strided In-Place Mutators (`fill`, `copy_into`, `axpy`)
    // ------------------------------------------------------------------------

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

// ============================================================================
// Mock CUDA Runtime Evaluator (`try_eval_mock_nanochat_kernel`)
// ============================================================================

/// Reads a typed argument from CUDA `kernel_params[index]`.
///
/// # Safety
/// `params` must point to an array of at least `index + 1` valid argument pointers matching `T`.
unsafe fn read_arg<T: Copy>(params: *mut *mut c_void, index: usize) -> Option<T> {
    if params.is_null() {
        return None;
    }
    // SAFETY: Caller guarantees `params` has at least `index + 1` slots.
    let slot = unsafe { *params.add(index) };
    if slot.is_null() {
        return None;
    }
    // SAFETY: `slot` is non-null and points to an initialized value of type `T`.
    Some(unsafe { ptr::read_unaligned(slot.cast::<T>()) })
}

#[inline]
fn nc_dt17_elem_bytes(dt17: i32) -> usize {
    match dt17 {
        0 | 3 | 15 => 4,
        1 | 2 | 13 | 14 => 2,
        4 | 5 | 6 | 9 | 10 => 1,
        7 | 8 | 11 | 16 => 8,
        12 => 16,
        _ => 4,
    }
}

#[inline]
fn nc_is_unsigned_int(dt17: i32) -> bool {
    matches!(dt17, 5 | 14 | 15 | 16)
}

#[inline]
fn nc_load_i64(buf: &[u8], idx: usize, dt17: i32) -> i64 {
    match dt17 {
        3 => {
            let s = idx.saturating_mul(4);
            buf.get(s..s + 4).map_or(0, |b| {
                i64::from(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            })
        }
        4 => buf.get(idx).map_or(0, |&b| i64::from(b as i8)),
        7 => {
            let s = idx.saturating_mul(8);
            buf.get(s..s + 8).map_or(0, |b| {
                i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
            })
        }
        13 => {
            let s = idx.saturating_mul(2);
            buf.get(s..s + 2)
                .map_or(0, |b| i64::from(i16::from_le_bytes([b[0], b[1]])))
        }
        _ => 0,
    }
}

#[inline]
fn nc_load_u64(buf: &[u8], idx: usize, dt17: i32) -> u64 {
    match dt17 {
        5 => buf.get(idx).map_or(0, |&b| u64::from(b)),
        14 => {
            let s = idx.saturating_mul(2);
            buf.get(s..s + 2)
                .map_or(0, |b| u64::from(u16::from_le_bytes([b[0], b[1]])))
        }
        15 => {
            let s = idx.saturating_mul(4);
            buf.get(s..s + 4).map_or(0, |b| {
                u64::from(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            })
        }
        16 => {
            let s = idx.saturating_mul(8);
            buf.get(s..s + 8).map_or(0, |b| {
                u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
            })
        }
        _ => 0,
    }
}

#[inline]
fn nc_store_i64(buf: &mut [u8], idx: usize, dt17: i32, v: i64) {
    match dt17 {
        3 => {
            let s = idx.saturating_mul(4);
            if let Some(dst) = buf.get_mut(s..s + 4) {
                dst.copy_from_slice(&(v as i32).to_le_bytes());
            }
        }
        4 => {
            if let Some(dst) = buf.get_mut(idx) {
                *dst = (v as i8) as u8;
            }
        }
        7 => {
            let s = idx.saturating_mul(8);
            if let Some(dst) = buf.get_mut(s..s + 8) {
                dst.copy_from_slice(&v.to_le_bytes());
            }
        }
        13 => {
            let s = idx.saturating_mul(2);
            if let Some(dst) = buf.get_mut(s..s + 2) {
                dst.copy_from_slice(&(v as i16).to_le_bytes());
            }
        }
        _ => {}
    }
}

#[inline]
fn nc_store_u64(buf: &mut [u8], idx: usize, dt17: i32, v: u64) {
    match dt17 {
        5 => {
            if let Some(dst) = buf.get_mut(idx) {
                *dst = v as u8;
            }
        }
        14 => {
            let s = idx.saturating_mul(2);
            if let Some(dst) = buf.get_mut(s..s + 2) {
                dst.copy_from_slice(&(v as u16).to_le_bytes());
            }
        }
        15 => {
            let s = idx.saturating_mul(4);
            if let Some(dst) = buf.get_mut(s..s + 4) {
                dst.copy_from_slice(&(v as u32).to_le_bytes());
            }
        }
        16 => {
            let s = idx.saturating_mul(8);
            if let Some(dst) = buf.get_mut(s..s + 8) {
                dst.copy_from_slice(&v.to_le_bytes());
            }
        }
        _ => {}
    }
}

#[inline]
fn nc_read_index(buf: &[u8], idx: usize, idx_is_i64: bool) -> i64 {
    if idx_is_i64 {
        let s = idx.saturating_mul(8);
        buf.get(s..s + 8).map_or(0, |b| {
            i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
        })
    } else {
        let s = idx.saturating_mul(4);
        buf.get(s..s + 4).map_or(0, |b| {
            i64::from(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        })
    }
}

#[inline]
fn nc_read_u32_le(buf: &[u8], idx: usize) -> u32 {
    let s = idx.saturating_mul(4);
    buf.get(s..s + 4)
        .map_or(0, |b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

#[inline]
fn nc_write_u32_le(buf: &mut [u8], idx: usize, val: u32) {
    let s = idx.saturating_mul(4);
    if let Some(dst) = buf.get_mut(s..s + 4) {
        dst.copy_from_slice(&val.to_le_bytes());
    }
}

#[inline]
fn nc_read_u64_le(buf: &[u8], idx: usize) -> u64 {
    let s = idx.saturating_mul(8);
    buf.get(s..s + 8).map_or(0, |b| {
        u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
    })
}

#[inline]
fn nc_write_u64_le(buf: &mut [u8], idx: usize, val: u64) {
    let s = idx.saturating_mul(8);
    if let Some(dst) = buf.get_mut(s..s + 8) {
        dst.copy_from_slice(&val.to_le_bytes());
    }
}

#[inline]
fn eval_broadcast2_coords(
    meta: &Broadcast2Meta,
    a_off: u64,
    b_off: u64,
    flat: usize,
) -> (usize, usize) {
    let mut rem = flat as u64;
    let mut ai = a_off as i64;
    let mut bi = b_off as i64;
    let rank = (meta.rank as usize).min(MAX_RANK);
    for d in (0..rank).rev() {
        let dim = meta.dims[d].max(1);
        let coord = rem % dim;
        rem /= dim;
        ai = ai.wrapping_add((coord as i64).wrapping_mul(meta.sa[d]));
        bi = bi.wrapping_add((coord as i64).wrapping_mul(meta.sb[d]));
    }
    (ai as usize, bi as usize)
}

#[inline]
fn eval_broadcast3_coords(
    meta: &Broadcast3Meta,
    a_off: u64,
    b_off: u64,
    c_off: u64,
    flat: usize,
) -> (usize, usize, usize) {
    let mut rem = flat as u64;
    let mut ai = a_off as i64;
    let mut bi = b_off as i64;
    let mut ci = c_off as i64;
    let rank = (meta.rank as usize).min(MAX_RANK);
    for d in (0..rank).rev() {
        let dim = meta.dims[d].max(1);
        let coord = rem % dim;
        rem /= dim;
        ai = ai.wrapping_add((coord as i64).wrapping_mul(meta.sa[d]));
        bi = bi.wrapping_add((coord as i64).wrapping_mul(meta.sb[d]));
        ci = ci.wrapping_add((coord as i64).wrapping_mul(meta.sc[d]));
    }
    (ai as usize, bi as usize, ci as usize)
}

#[inline]
fn eval_strided1_coord(meta: &Strided1Meta, off: u64, flat: usize) -> usize {
    let mut rem = flat as u64;
    let mut di = off as i64;
    let rank = (meta.rank as usize).min(MAX_RANK);
    for d in (0..rank).rev() {
        let dim = meta.dims[d].max(1);
        let coord = rem % dim;
        rem /= dim;
        di = di.wrapping_add((coord as i64).wrapping_mul(meta.strides[d]));
    }
    di as usize
}

#[inline]
fn lerp_f32_mock(start: f32, end: f32, weight: f32) -> f32 {
    if weight.abs() < 0.5 {
        start + weight * (end - start)
    } else {
        end - (end - start) * (1.0 - weight)
    }
}

#[inline]
fn eval_unary_bwd_f32(op: UnaryOp, gv: f32, xv: f32) -> f32 {
    const INV_SQRT_2PI: f32 = 0.398_942_280_401_432_7_f64 as f32;
    const FRAC_2_SQRT_PI: f32 = std::f32::consts::FRAC_2_SQRT_PI;
    match op {
        UnaryOp::Neg => -gv,
        UnaryOp::Abs => {
            if xv.is_nan() {
                f32::NAN
            } else if xv > 0.0 {
                gv
            } else if xv < 0.0 {
                -gv
            } else {
                0.0
            }
        }
        UnaryOp::Exp => gv * xv.exp(),
        UnaryOp::Log => gv / xv,
        UnaryOp::Sqrt => gv / (2.0 * xv.sqrt()),
        UnaryOp::Rsqrt => -0.5 * gv / (xv * xv.sqrt()),
        UnaryOp::Silu => {
            if xv.is_infinite() {
                if xv > 0.0 {
                    gv
                } else {
                    gv * 0.0
                }
            } else {
                let sig = 1.0 / (1.0 + (-xv).exp());
                gv * sig * (1.0 + xv * (1.0 - sig))
            }
        }
        UnaryOp::Gelu => {
            let cdf = 0.5 * (1.0 + erf_f64(f64::from(xv) * std::f64::consts::FRAC_1_SQRT_2) as f32);
            let x_pdf = if xv.is_infinite() {
                0.0
            } else {
                xv * (-0.5 * xv * xv).exp() * INV_SQRT_2PI
            };
            gv * (cdf + x_pdf)
        }
        UnaryOp::Relu => {
            if xv <= 0.0 {
                0.0
            } else {
                gv
            }
        }
        UnaryOp::Tanh => {
            let t = xv.tanh();
            gv * (1.0 - t * t)
        }
        UnaryOp::Sigmoid => {
            let s = 1.0 / (1.0 + (-xv).exp());
            gv * s * (1.0 - s)
        }
        UnaryOp::Sin => gv * xv.cos(),
        UnaryOp::Cos => -gv * xv.sin(),
        UnaryOp::Square => 2.0 * xv * gv,
        UnaryOp::Reciprocal => -gv / (xv * xv),
        UnaryOp::Asin => gv / (1.0 - xv * xv).sqrt(),
        UnaryOp::Acos => -gv / (1.0 - xv * xv).sqrt(),
        UnaryOp::Atan => gv / (1.0 + xv * xv),
        UnaryOp::Sinh => gv * xv.cosh(),
        UnaryOp::Cosh => gv * xv.sinh(),
        UnaryOp::Erf => gv * FRAC_2_SQRT_PI * (-(xv * xv)).exp(),
        UnaryOp::Erfc => -gv * FRAC_2_SQRT_PI * (-(xv * xv)).exp(),
        UnaryOp::Expm1 => gv * xv.exp(),
        UnaryOp::Log1p => gv / (1.0 + xv),
        UnaryOp::Floor | UnaryOp::Ceil | UnaryOp::Round | UnaryOp::Trunc | UnaryOp::Sign => 0.0,
        UnaryOp::Acosh => gv / ((xv - 1.0) * (xv + 1.0) + 0.0).sqrt(),
        UnaryOp::Asinh => gv / (xv * xv + 1.0).sqrt(),
        UnaryOp::Atanh => gv / (1.0 - xv * xv),
    }
}

/// Evaluates any NanoChat CUDA kernel launched on the built-in host-RAM mock CUDA runtime.
///
/// Hook directly inside `mock_cuda_runtime::simulate_cuda_kernel`'s fallback arm in
/// `ops_dispatch.rs`:
/// ```ignore
/// _ => {
///     let _ = unsafe {
///         crate::cuda::ops_dispatch_nanochat::try_eval_mock_nanochat_kernel(
///             kernel_name,
///             params,
///             clone_vram,
///             write_vram,
///         )
///     };
/// }
/// ```
///
/// Returns `true` if `name` matched one of the 18 NanoChat CUDA kernels, or `false` otherwise.
///
/// # Safety
/// `params` must be null or point to a valid CUDA `kernelParams` array adhering to `name`'s ABI.
pub(crate) unsafe fn try_eval_mock_nanochat_kernel(
    name: &str,
    params: *mut *mut c_void,
    clone_vram: fn(u64) -> Option<Vec<u8>>,
    write_vram: fn(u64, &[u8]),
) -> bool {
    if params.is_null() {
        return false;
    }
    match name {
        "fire_cuda_binary_broadcast" => {
            // SAFETY: Matches `CudaContext::launch_binary_broadcast` 9-arg ABI.
            let (
                Some(a_ptr),
                Some(b_ptr),
                Some(out_ptr),
                Some(a_off),
                Some(b_off),
                Some(n),
                Some(meta),
                Some(op_code),
                Some(dt17),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<Broadcast2Meta>(params, 6),
                    read_arg::<u32>(params, 7),
                    read_arg::<i32>(params, 8),
                )
            })
            else {
                return true;
            };
            if let (Some(a), Some(b)) = (clone_vram(a_ptr), clone_vram(b_ptr)) {
                let n_u = n as usize;
                let mut out = vec![0u8; n_u.saturating_mul(nc_dt17_elem_bytes(dt17))];
                let is_flt = matches!(dt17, 0..=2);
                let is_u = nc_is_unsigned_int(dt17);
                let op = binary_from_code(op_code).unwrap_or(BinaryOp::Add);
                for flat in 0..n_u {
                    let (ai, bi) = eval_broadcast2_coords(&meta, a_off, b_off, flat);
                    if is_flt {
                        let av = load_float_elem(&a, ai, dt17);
                        let bv = load_float_elem(&b, bi, dt17);
                        store_float_elem(&mut out, flat, dt17, apply_binary_f32(op, av, bv));
                    } else if is_u {
                        let av = nc_load_u64(&a, ai, dt17);
                        let bv = nc_load_u64(&b, bi, dt17);
                        let r = match op_code {
                            0 => av.wrapping_add(bv),
                            1 => av.wrapping_sub(bv),
                            2 => av.wrapping_mul(bv),
                            3 => av.checked_div(bv).unwrap_or(0),
                            4 => av.max(bv),
                            _ => av.min(bv),
                        };
                        nc_store_u64(&mut out, flat, dt17, r);
                    } else {
                        let av = nc_load_i64(&a, ai, dt17);
                        let bv = nc_load_i64(&b, bi, dt17);
                        let r = match op_code {
                            0 => av.wrapping_add(bv),
                            1 => av.wrapping_sub(bv),
                            2 => av.wrapping_mul(bv),
                            3 => {
                                if bv == 0 {
                                    0
                                } else {
                                    av.wrapping_div(bv)
                                }
                            }
                            4 => av.max(bv),
                            _ => av.min(bv),
                        };
                        nc_store_i64(&mut out, flat, dt17, r);
                    }
                }
                write_vram(out_ptr, &out);
            }
            true
        }
        "fire_cuda_lerp_scalar" => {
            // SAFETY: Matches `CudaContext::launch_lerp_scalar` 9-arg ABI.
            let (
                Some(s_ptr),
                Some(e_ptr),
                Some(out_ptr),
                Some(s_off),
                Some(e_off),
                Some(n),
                Some(meta),
                Some(weight),
                Some(dt),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<Broadcast2Meta>(params, 6),
                    read_arg::<f32>(params, 7),
                    read_arg::<i32>(params, 8),
                )
            })
            else {
                return true;
            };
            if let (Some(s), Some(e)) = (clone_vram(s_ptr), clone_vram(e_ptr)) {
                let n_u = n as usize;
                let mut out = vec![0u8; n_u.saturating_mul(elem_bytes_for_float_code(dt))];
                for flat in 0..n_u {
                    let (si, ei) = eval_broadcast2_coords(&meta, s_off, e_off, flat);
                    let sv = load_float_elem(&s, si, dt);
                    let ev = load_float_elem(&e, ei, dt);
                    store_float_elem(&mut out, flat, dt, lerp_f32_mock(sv, ev, weight));
                }
                write_vram(out_ptr, &out);
            }
            true
        }
        "fire_cuda_lerp_scalar_inplace" => {
            // SAFETY: Matches `CudaContext::launch_lerp_scalar_inplace` 7-arg ABI.
            let (Some(dst), Some(end), Some(dst_off), Some(end_off), Some(n), Some(w), Some(dt)) =
                (unsafe {
                    (
                        read_arg::<u64>(params, 0),
                        read_arg::<u64>(params, 1),
                        read_arg::<u64>(params, 2),
                        read_arg::<u64>(params, 3),
                        read_arg::<u64>(params, 4),
                        read_arg::<f32>(params, 5),
                        read_arg::<i32>(params, 6),
                    )
                })
            else {
                return true;
            };
            if let (Some(mut dst_buf), Some(end_buf)) = (clone_vram(dst), clone_vram(end)) {
                for i in 0..n as usize {
                    let di = dst_off as usize + i;
                    let ei = end_off as usize + i;
                    let a = load_float_elem(&dst_buf, di, dt);
                    let b = load_float_elem(&end_buf, ei, dt);
                    store_float_elem(&mut dst_buf, di, dt, lerp_f32_mock(a, b, w));
                }
                write_vram(dst, &dst_buf);
            }
            true
        }
        "fire_cuda_lerp_tensor" => {
            // SAFETY: Matches `CudaContext::launch_lerp_tensor` 10-arg ABI.
            let (
                Some(s_ptr),
                Some(e_ptr),
                Some(w_ptr),
                Some(out_ptr),
                Some(s_off),
                Some(e_off),
                Some(w_off),
                Some(n),
                Some(meta),
                Some(dt),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<u64>(params, 6),
                    read_arg::<u64>(params, 7),
                    read_arg::<Broadcast3Meta>(params, 8),
                    read_arg::<i32>(params, 9),
                )
            })
            else {
                return true;
            };
            if let (Some(s), Some(e), Some(w)) =
                (clone_vram(s_ptr), clone_vram(e_ptr), clone_vram(w_ptr))
            {
                let n_u = n as usize;
                let mut out = vec![0u8; n_u.saturating_mul(elem_bytes_for_float_code(dt))];
                for flat in 0..n_u {
                    let (si, ei, wi) = eval_broadcast3_coords(&meta, s_off, e_off, w_off, flat);
                    let sv = load_float_elem(&s, si, dt);
                    let ev = load_float_elem(&e, ei, dt);
                    let wv = load_float_elem(&w, wi, dt);
                    store_float_elem(&mut out, flat, dt, lerp_f32_mock(sv, ev, wv));
                }
                write_vram(out_ptr, &out);
            }
            true
        }
        "fire_cuda_clamp" => {
            // SAFETY: Matches `CudaContext::run_clamp` 9-arg ABI.
            let (
                Some(x_ptr),
                Some(out_ptr),
                Some(x_off),
                Some(n),
                Some(has_min),
                Some(min_val),
                Some(has_max),
                Some(max_val),
                Some(dt),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u32>(params, 4),
                    read_arg::<f32>(params, 5),
                    read_arg::<u32>(params, 6),
                    read_arg::<f32>(params, 7),
                    read_arg::<i32>(params, 8),
                )
            })
            else {
                return true;
            };
            if let Some(x) = clone_vram(x_ptr) {
                let n_u = n as usize;
                let mut out = vec![0u8; n_u.saturating_mul(elem_bytes_for_float_code(dt))];
                for idx in 0..n_u {
                    let v = load_float_elem(&x, (x_off as usize).saturating_add(idx), dt);
                    let mut r = v;
                    if !v.is_nan() {
                        if has_min != 0 {
                            if min_val.is_nan() {
                                r = f32::NAN;
                            } else if r < min_val {
                                r = min_val;
                            }
                        }
                        if !r.is_nan() && has_max != 0 {
                            if max_val.is_nan() {
                                r = f32::NAN;
                            } else if r > max_val {
                                r = max_val;
                            }
                        }
                    }
                    store_float_elem(&mut out, idx, dt, r);
                }
                write_vram(out_ptr, &out);
            }
            true
        }
        "fire_cuda_clamp_bwd" => {
            // SAFETY: Matches `CudaContext::run_clamp_backward` 11-arg ABI.
            let (
                Some(go_ptr),
                Some(x_ptr),
                Some(out_ptr),
                Some(go_off),
                Some(x_off),
                Some(n),
                Some(has_min),
                Some(min_val),
                Some(has_max),
                Some(max_val),
                Some(dt),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<u32>(params, 6),
                    read_arg::<f32>(params, 7),
                    read_arg::<u32>(params, 8),
                    read_arg::<f32>(params, 9),
                    read_arg::<i32>(params, 10),
                )
            })
            else {
                return true;
            };
            if let (Some(go), Some(x)) = (clone_vram(go_ptr), clone_vram(x_ptr)) {
                let n_u = n as usize;
                let mut out = vec![0u8; n_u.saturating_mul(elem_bytes_for_float_code(dt))];
                for idx in 0..n_u {
                    let xv = load_float_elem(&x, (x_off as usize).saturating_add(idx), dt);
                    let gv = load_float_elem(&go, (go_off as usize).saturating_add(idx), dt);
                    let ok_min = has_min == 0 || xv > min_val;
                    let ok_max = has_max == 0 || xv < max_val;
                    store_float_elem(&mut out, idx, dt, if ok_min && ok_max { gv } else { 0.0 });
                }
                write_vram(out_ptr, &out);
            }
            true
        }
        "fire_cuda_ce_ext_fwd" => {
            // SAFETY: Matches `CudaContext::run_cross_entropy_ext` 13-arg ABI.
            let (
                Some(l_ptr),
                Some(t_ptr),
                Some(rl_ptr),
                Some(rv_ptr),
                Some(err_ptr),
                Some(l_off),
                Some(t_off),
                Some(rows),
                Some(vocab),
                Some(ignore_index),
                Some(label_smoothing),
                Some(idx_is_i64),
                Some(dt),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<u64>(params, 6),
                    read_arg::<u64>(params, 7),
                    read_arg::<u64>(params, 8),
                    read_arg::<i64>(params, 9),
                    read_arg::<f32>(params, 10),
                    read_arg::<i32>(params, 11),
                    read_arg::<i32>(params, 12),
                )
            })
            else {
                return true;
            };
            if let (Some(logits), Some(targets)) = (clone_vram(l_ptr), clone_vram(t_ptr)) {
                let n = rows as usize;
                let v = vocab as usize;
                let is_i64 = idx_is_i64 != 0;
                let mut rl = vec![0u8; n.saturating_mul(4)];
                let mut rv = vec![0u8; n.saturating_mul(4)];
                let mut oob = false;
                for r in 0..n {
                    let target =
                        nc_read_index(&targets, (t_off as usize).saturating_add(r), is_i64);
                    if target == ignore_index {
                        write_f32_le(&mut rl, r, 0.0);
                        nc_write_u32_le(&mut rv, r, 0);
                        continue;
                    }
                    if target < 0 || (target as usize) >= v {
                        oob = true;
                        write_f32_le(&mut rl, r, 0.0);
                        nc_write_u32_le(&mut rv, r, 0);
                        continue;
                    }
                    let base = (l_off as usize).saturating_add(r.saturating_mul(v));
                    let mut row_max = f32::NEG_INFINITY;
                    for c in 0..v {
                        let z = load_float_elem(&logits, base + c, dt);
                        if z.is_nan() || (!row_max.is_nan() && z > row_max) {
                            row_max = z;
                        }
                    }
                    let mut sum_exp = 0.0f32;
                    let mut sum_diff = 0.0f32;
                    for c in 0..v {
                        let z = load_float_elem(&logits, base + c, dt);
                        sum_exp += (z - row_max).exp();
                        if label_smoothing > 0.0 {
                            sum_diff += row_max - z;
                        }
                    }
                    let log_sum = sum_exp.ln();
                    let lse = row_max + log_sum;
                    let nll_part = if label_smoothing < 1.0 {
                        let tz = load_float_elem(&logits, base + (target as usize), dt);
                        (1.0 - label_smoothing) * (lse - tz)
                    } else {
                        0.0
                    };
                    let smooth_part = if label_smoothing > 0.0 {
                        label_smoothing * (log_sum + sum_diff / (v as f32))
                    } else {
                        0.0
                    };
                    write_f32_le(&mut rl, r, nll_part + smooth_part);
                    nc_write_u32_le(&mut rv, r, 1);
                }
                write_vram(rl_ptr, &rl);
                write_vram(rv_ptr, &rv);
                if oob && err_ptr != 0 {
                    write_vram(err_ptr, &1u32.to_le_bytes());
                }
            }
            true
        }
        "fire_cuda_ce_reduce_finalize" => {
            // SAFETY: Matches `fire_cuda_ce_reduce_finalize` 6-arg ABI.
            let (Some(rl_ptr), Some(rv_ptr), Some(out_ptr), Some(rows), Some(is_mean), Some(dt)) =
                (unsafe {
                    (
                        read_arg::<u64>(params, 0),
                        read_arg::<u64>(params, 1),
                        read_arg::<u64>(params, 2),
                        read_arg::<u64>(params, 3),
                        read_arg::<u32>(params, 4),
                        read_arg::<i32>(params, 5),
                    )
                })
            else {
                return true;
            };
            if let (Some(rl), Some(rv)) = (clone_vram(rl_ptr), clone_vram(rv_ptr)) {
                let n = rows as usize;
                let mut total = 0.0f64;
                let mut valid = 0u64;
                for i in 0..n {
                    if nc_read_u32_le(&rv, i) != 0 {
                        total += f64::from(read_f32_le(&rl, i));
                        valid += 1;
                    }
                }
                let val = if is_mean != 0 {
                    if valid == 0 {
                        f32::NAN
                    } else {
                        (total / (valid as f64)) as f32
                    }
                } else {
                    total as f32
                };
                let mut out = vec![0u8; elem_bytes_for_float_code(dt)];
                store_float_elem(&mut out, 0, dt, val);
                write_vram(out_ptr, &out);
            }
            true
        }
        "fire_cuda_ce_ext_bwd" => {
            // SAFETY: Matches `CudaContext::run_cross_entropy_ext_backward_scaled` 17-arg ABI.
            let (
                Some(go_ptr),
                Some(l_ptr),
                Some(t_ptr),
                Some(gl_ptr),
                Some(err_ptr),
                Some(go_off),
                Some(l_off),
                Some(t_off),
                Some(rows),
                Some(vocab),
                Some(valid_count),
                Some(ignore_index),
                Some(label_smoothing),
                Some(ext_scale),
                Some(red_mode),
                Some(idx_is_i64),
                Some(dt),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<u64>(params, 6),
                    read_arg::<u64>(params, 7),
                    read_arg::<u64>(params, 8),
                    read_arg::<u64>(params, 9),
                    read_arg::<u64>(params, 10),
                    read_arg::<i64>(params, 11),
                    read_arg::<f32>(params, 12),
                    read_arg::<f32>(params, 13),
                    read_arg::<u32>(params, 14),
                    read_arg::<i32>(params, 15),
                    read_arg::<i32>(params, 16),
                )
            })
            else {
                return true;
            };
            if let (Some(go), Some(logits), Some(targets)) =
                (clone_vram(go_ptr), clone_vram(l_ptr), clone_vram(t_ptr))
            {
                let n = rows as usize;
                let v = vocab as usize;
                let is_i64 = idx_is_i64 != 0;
                let mut out = vec![
                    0u8;
                    n.saturating_mul(v)
                        .saturating_mul(elem_bytes_for_float_code(dt))
                ];
                let mut oob = false;
                let smooth_w = label_smoothing / (v as f32);
                let target_w = 1.0f32 - label_smoothing;

                for r in 0..n {
                    let target =
                        nc_read_index(&targets, (t_off as usize).saturating_add(r), is_i64);
                    let out_base = r.saturating_mul(v);
                    if target == ignore_index {
                        for c in 0..v {
                            store_float_elem(&mut out, out_base + c, dt, 0.0);
                        }
                        continue;
                    }
                    if target < 0 || (target as usize) >= v {
                        oob = true;
                        for c in 0..v {
                            store_float_elem(&mut out, out_base + c, dt, 0.0);
                        }
                        continue;
                    }
                    let in_base = (l_off as usize).saturating_add(out_base);
                    let mut row_max = f32::NEG_INFINITY;
                    for c in 0..v {
                        let z = load_float_elem(&logits, in_base + c, dt);
                        if z.is_nan() || (!row_max.is_nan() && z > row_max) {
                            row_max = z;
                        }
                    }
                    let mut sum_exp = 0.0f32;
                    for c in 0..v {
                        let z = load_float_elem(&logits, in_base + c, dt);
                        sum_exp += (z - row_max).exp();
                    }
                    let inv_sum = 1.0f32 / sum_exp;
                    let row_scale = match red_mode {
                        0 => {
                            load_float_elem(&go, (go_off as usize).saturating_add(r), dt)
                                * ext_scale
                        }
                        1 => {
                            if valid_count > 0 {
                                (load_float_elem(&go, go_off as usize, dt) / (valid_count as f32))
                                    * ext_scale
                            } else {
                                0.0
                            }
                        }
                        _ => load_float_elem(&go, go_off as usize, dt) * ext_scale,
                    };
                    let target_u = target as usize;
                    for c in 0..v {
                        let z = load_float_elem(&logits, in_base + c, dt);
                        let p = (z - row_max).exp() * inv_sum;
                        let q = if c == target_u {
                            smooth_w + target_w
                        } else {
                            smooth_w
                        };
                        store_float_elem(&mut out, out_base + c, dt, row_scale * (p - q));
                    }
                }
                write_vram(gl_ptr, &out);
                if oob && err_ptr != 0 {
                    write_vram(err_ptr, &1u32.to_le_bytes());
                }
            }
            true
        }
        "fire_cuda_count_valid_targets" => {
            // SAFETY: Matches `fire_cuda_count_valid_targets` 7-arg ABI.
            let (
                Some(t_ptr),
                Some(out_ptr),
                Some(t_off),
                Some(n),
                Some(vocab),
                Some(ignore_index),
                Some(idx_is_i64),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<i64>(params, 5),
                    read_arg::<i32>(params, 6),
                )
            })
            else {
                return true;
            };
            if let (Some(targets), Some(mut cnt_buf)) = (clone_vram(t_ptr), clone_vram(out_ptr)) {
                let is_i64 = idx_is_i64 != 0;
                let mut valid = 0u64;
                for i in 0..(n as usize) {
                    let t = nc_read_index(&targets, (t_off as usize).saturating_add(i), is_i64);
                    if t != ignore_index && (vocab == 0 || (t >= 0 && (t as u64) < vocab)) {
                        valid += 1;
                    }
                }
                let prev = nc_read_u64_le(&cnt_buf, 0);
                nc_write_u64_le(&mut cnt_buf, 0, prev.wrapping_add(valid));
                write_vram(out_ptr, &cnt_buf);
            }
            true
        }
        "fire_cuda_rms_norm_bwd" | "fire_cuda_rms_norm_bwd128" => {
            // SAFETY: Matches `CudaContext::run_rms_norm_backward` 13-arg ABI.
            let (
                Some(go_ptr),
                Some(x_ptr),
                Some(w_ptr),
                Some(gx_ptr),
                Some(gw_ptr),
                Some(go_off),
                Some(x_off),
                Some(w_off),
                Some(rows),
                Some(dim),
                Some(eps),
                Some(has_weight),
                Some(dt),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<u64>(params, 6),
                    read_arg::<u64>(params, 7),
                    read_arg::<u64>(params, 8),
                    read_arg::<u64>(params, 9),
                    read_arg::<f32>(params, 10),
                    read_arg::<i32>(params, 11),
                    read_arg::<i32>(params, 12),
                )
            })
            else {
                return true;
            };
            if let (Some(go), Some(x)) = (clone_vram(go_ptr), clone_vram(x_ptr)) {
                let w = if has_weight != 0 {
                    clone_vram(w_ptr)
                } else {
                    None
                };
                let mut gw = if has_weight != 0 {
                    clone_vram(gw_ptr)
                } else {
                    None
                };
                let r_n = rows as usize;
                let d_n = dim as usize;
                let mut gx = vec![
                    0u8;
                    r_n.saturating_mul(d_n)
                        .saturating_mul(elem_bytes_for_float_code(dt))
                ];
                for r in 0..r_n {
                    let row_base = r.saturating_mul(d_n);
                    let mut sum_sq = 0.0f32;
                    let mut dot = 0.0f32;
                    for j in 0..d_n {
                        let xv = load_float_elem(&x, (x_off as usize) + row_base + j, dt);
                        let dy = load_float_elem(&go, (go_off as usize) + row_base + j, dt);
                        let wv = w
                            .as_deref()
                            .map_or(1.0f32, |wb| load_float_elem(wb, (w_off as usize) + j, dt));
                        sum_sq += xv * xv;
                        dot += dy * wv * xv;
                    }
                    let rstd = 1.0f32 / (sum_sq / (d_n as f32) + eps).sqrt();
                    let c = dot * rstd * rstd / (d_n as f32);
                    for j in 0..d_n {
                        let xv = load_float_elem(&x, (x_off as usize) + row_base + j, dt);
                        let dy = load_float_elem(&go, (go_off as usize) + row_base + j, dt);
                        let wv = w
                            .as_deref()
                            .map_or(1.0f32, |wb| load_float_elem(wb, (w_off as usize) + j, dt));
                        let dx = rstd * (dy * wv - xv * c);
                        store_float_elem(&mut gx, row_base + j, dt, dx);
                        if let Some(gw_buf) = gw.as_mut() {
                            let prev = read_f32_le(gw_buf, j);
                            write_f32_le(gw_buf, j, prev + dy * xv * rstd);
                        }
                    }
                }
                write_vram(gx_ptr, &gx);
                if let Some(gw_buf) = gw {
                    write_vram(gw_ptr, &gw_buf);
                }
            }
            true
        }
        "fire_cuda_unary_bwd" => {
            // SAFETY: Matches `CudaContext::launch_unary_bwd` 8-arg ABI.
            let (
                Some(go_ptr),
                Some(x_ptr),
                Some(out_ptr),
                Some(go_off),
                Some(x_off),
                Some(n),
                Some(op_code),
                Some(dt),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<u32>(params, 6),
                    read_arg::<i32>(params, 7),
                )
            })
            else {
                return true;
            };
            if let (Some(go), Some(x), Some(op)) = (
                clone_vram(go_ptr),
                clone_vram(x_ptr),
                unary_from_code(op_code),
            ) {
                let n_u = n as usize;
                let mut out = vec![0u8; n_u.saturating_mul(elem_bytes_for_float_code(dt))];
                for idx in 0..n_u {
                    let gv = load_float_elem(&go, (go_off as usize).saturating_add(idx), dt);
                    let xv = load_float_elem(&x, (x_off as usize).saturating_add(idx), dt);
                    store_float_elem(&mut out, idx, dt, eval_unary_bwd_f32(op, gv, xv));
                }
                write_vram(out_ptr, &out);
            }
            true
        }
        "fire_cuda_tanh_bwd_from_output_f32" => {
            // SAFETY: Matches the six-argument saved-output tanh backward ABI.
            let (
                Some(grad_ptr),
                Some(output_ptr),
                Some(grad_in_ptr),
                Some(grad_offset),
                Some(output_offset),
                Some(n),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                )
            })
            else {
                return true;
            };
            if let (Some(grad), Some(output)) = (clone_vram(grad_ptr), clone_vram(output_ptr)) {
                let mut grad_in = Vec::with_capacity((n as usize).saturating_mul(4));
                for index in 0..n as usize {
                    let upstream = load_float_elem(&grad, grad_offset as usize + index, 0);
                    let y = load_float_elem(&output, output_offset as usize + index, 0);
                    grad_in.extend_from_slice(&(upstream * (1.0 - y * y)).to_le_bytes());
                }
                write_vram(grad_in_ptr, &grad_in);
            }
            true
        }
        "fire_cuda_embedding_fwd" => {
            // SAFETY: Matches `CudaContext::run_embedding` 11-arg ABI.
            let (
                Some(w_ptr),
                Some(i_ptr),
                Some(out_ptr),
                Some(err_ptr),
                Some(w_off),
                Some(idx_off),
                Some(num_indices),
                Some(vocab_size),
                Some(embed_dim),
                Some(idx_is_i64),
                Some(elem_bytes),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<u64>(params, 6),
                    read_arg::<u64>(params, 7),
                    read_arg::<u64>(params, 8),
                    read_arg::<i32>(params, 9),
                    read_arg::<u32>(params, 10),
                )
            })
            else {
                return true;
            };
            if let (Some(w), Some(indices)) = (clone_vram(w_ptr), clone_vram(i_ptr)) {
                let n_idx = num_indices as usize;
                let vocab = vocab_size as usize;
                let dim = embed_dim as usize;
                let eb = elem_bytes as usize;
                let is_i64 = idx_is_i64 != 0;
                let mut out = vec![0u8; n_idx.saturating_mul(dim).saturating_mul(eb)];
                let mut oob = false;
                for row in 0..n_idx {
                    let raw =
                        nc_read_index(&indices, (idx_off as usize).saturating_add(row), is_i64);
                    if raw < 0 || (raw as usize) >= vocab {
                        oob = true;
                        continue;
                    }
                    let tok = raw as usize;
                    for col in 0..dim {
                        let s_elem = (w_off as usize).saturating_add(tok * dim + col);
                        let d_elem = row * dim + col;
                        let sb = s_elem.saturating_mul(eb);
                        let db = d_elem.saturating_mul(eb);
                        if let (Some(s_sl), Some(d_sl)) =
                            (w.get(sb..sb + eb), out.get_mut(db..db + eb))
                        {
                            d_sl.copy_from_slice(s_sl);
                        }
                    }
                }
                if !out.is_empty() {
                    write_vram(out_ptr, &out);
                }
                if oob && err_ptr != 0 {
                    write_vram(err_ptr, &1u32.to_le_bytes());
                }
            }
            true
        }
        "fire_cuda_embedding_bwd" => {
            // SAFETY: Matches `CudaContext::run_embedding_backward` 11-arg ABI.
            let (
                Some(go_ptr),
                Some(i_ptr),
                Some(gw_ptr),
                Some(err_ptr),
                Some(go_off),
                Some(idx_off),
                Some(num_indices),
                Some(vocab_size),
                Some(embed_dim),
                Some(idx_is_i64),
                Some(dt),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<u64>(params, 6),
                    read_arg::<u64>(params, 7),
                    read_arg::<u64>(params, 8),
                    read_arg::<i32>(params, 9),
                    read_arg::<i32>(params, 10),
                )
            })
            else {
                return true;
            };
            if let (Some(go), Some(indices)) = (clone_vram(go_ptr), clone_vram(i_ptr)) {
                let n_idx = num_indices as usize;
                let vocab = vocab_size as usize;
                let dim = embed_dim as usize;
                let is_i64 = idx_is_i64 != 0;
                let mut gw = clone_vram(gw_ptr).unwrap_or_default();
                let mut oob = false;
                for row in 0..n_idx {
                    let raw =
                        nc_read_index(&indices, (idx_off as usize).saturating_add(row), is_i64);
                    if raw < 0 || (raw as usize) >= vocab {
                        oob = true;
                        continue;
                    }
                    let tok = raw as usize;
                    for col in 0..dim {
                        let g = load_float_elem(&go, (go_off as usize) + row * dim + col, dt);
                        let dst_idx = tok * dim + col;
                        let prev = read_f32_le(&gw, dst_idx);
                        write_f32_le(&mut gw, dst_idx, prev + g);
                    }
                }
                if !gw.is_empty() {
                    write_vram(gw_ptr, &gw);
                }
                if oob && err_ptr != 0 {
                    write_vram(err_ptr, &1u32.to_le_bytes());
                }
            }
            true
        }
        "fire_cuda_apply_rope_fwd" | "fire_cuda_apply_rope_bwd" => {
            // SAFETY: Matches `run_apply_rope` / `run_apply_rope_backward` 9-arg ABI.
            let (
                Some(in_ptr),
                Some(out_ptr),
                Some(in_off),
                Some(bh_total),
                Some(seq_len),
                Some(head_dim),
                Some(pos_offset),
                Some(theta),
                Some(dt),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<u64>(params, 6),
                    read_arg::<f32>(params, 7),
                    read_arg::<i32>(params, 8),
                )
            })
            else {
                return true;
            };
            if let Some(inp) = clone_vram(in_ptr) {
                let bh_n = bh_total as usize;
                let t_n = seq_len as usize;
                let d_n = head_dim as usize;
                let half = d_n / 2;
                let total = bh_n.saturating_mul(t_n).saturating_mul(d_n);
                let mut out = vec![0u8; total.saturating_mul(elem_bytes_for_float_code(dt))];
                let is_bwd = name == "fire_cuda_apply_rope_bwd";
                for bh in 0..bh_n {
                    for t in 0..t_n {
                        let base = (bh * t_n + t) * d_n;
                        let pos = (pos_offset as usize + t) as f32;
                        for k in 0..half {
                            let inv_freq = 1.0f32 / theta.powf((2 * k) as f32 / (d_n as f32));
                            let (s, c) = (pos * inv_freq).sin_cos();
                            let idx1 = base + k;
                            let idx2 = idx1 + half;
                            let v1 = load_float_elem(&inp, (in_off as usize) + idx1, dt);
                            let v2 = load_float_elem(&inp, (in_off as usize) + idx2, dt);
                            if is_bwd {
                                store_float_elem(&mut out, idx1, dt, v1 * c + v2 * s);
                                store_float_elem(&mut out, idx2, dt, v2 * c - v1 * s);
                            } else {
                                store_float_elem(&mut out, idx1, dt, v1 * c - v2 * s);
                                store_float_elem(&mut out, idx2, dt, v2 * c + v1 * s);
                            }
                        }
                    }
                }
                write_vram(out_ptr, &out);
            }
            true
        }
        "fire_cuda_fill_strided" => {
            // SAFETY: Matches `CudaContext::launch_fill_strided` 7-arg ABI.
            let (
                Some(dst_ptr),
                Some(dst_off),
                Some(n),
                Some(meta),
                Some(elem_bytes),
                Some(pat_lo),
                Some(pat_hi),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<Strided1Meta>(params, 3),
                    read_arg::<u32>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<u64>(params, 6),
                )
            })
            else {
                return true;
            };
            if let Some(mut dst) = clone_vram(dst_ptr) {
                let mut pat = [0u8; 16];
                pat[..8].copy_from_slice(&pat_lo.to_le_bytes());
                pat[8..16].copy_from_slice(&pat_hi.to_le_bytes());
                let eb = (elem_bytes as usize).min(16);
                for flat in 0..(n as usize) {
                    let di = eval_strided1_coord(&meta, dst_off, flat);
                    let db = di.saturating_mul(eb);
                    if let Some(dst_sl) = dst.get_mut(db..db + eb) {
                        dst_sl.copy_from_slice(&pat[..eb]);
                    }
                }
                write_vram(dst_ptr, &dst);
            }
            true
        }
        "fire_cuda_copy_into_strided" => {
            // SAFETY: Matches `CudaContext::launch_copy_into_strided` 7-arg ABI.
            let (
                Some(src_ptr),
                Some(dst_ptr),
                Some(src_off),
                Some(dst_off),
                Some(n),
                Some(meta),
                Some(elem_bytes),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<Strided1Meta>(params, 5),
                    read_arg::<u32>(params, 6),
                )
            })
            else {
                return true;
            };
            if let (Some(src), Some(mut dst)) = (clone_vram(src_ptr), clone_vram(dst_ptr)) {
                let eb = elem_bytes as usize;
                for flat in 0..(n as usize) {
                    let di = eval_strided1_coord(&meta, dst_off, flat);
                    let sb = (src_off as usize).saturating_add(flat).saturating_mul(eb);
                    let db = di.saturating_mul(eb);
                    if let (Some(src_sl), Some(dst_sl)) =
                        (src.get(sb..sb + eb), dst.get_mut(db..db + eb))
                    {
                        dst_sl.copy_from_slice(src_sl);
                    }
                }
                write_vram(dst_ptr, &dst);
            }
            true
        }
        "fire_cuda_adamw_f32_step" => {
            // SAFETY: Matches the four pointers, element count, and six FP32 scalars in the ABI.
            let [Some(param), Some(grad), Some(first), Some(second), Some(n)] =
                [0, 1, 2, 3, 4].map(|i| unsafe { read_arg::<u64>(params, i) })
            else {
                return true;
            };
            let [Some(decay), Some(m_weight), Some(v_weight), Some(bias2), Some(eps), Some(step)] =
                [5, 6, 7, 8, 9, 10].map(|i| unsafe { read_arg::<f32>(params, i) })
            else {
                return true;
            };
            if let (Some(mut p), Some(g), Some(mut m), Some(mut v)) = (
                clone_vram(param),
                clone_vram(grad),
                clone_vram(first),
                clone_vram(second),
            ) {
                let lerp = |start: f32, end: f32, weight: f32| {
                    let delta = end - start;
                    if weight.abs() < 0.5 {
                        weight.mul_add(delta, start)
                    } else {
                        (weight - 1.0).mul_add(delta, end)
                    }
                };
                for i in 0..n as usize {
                    let g = read_f32_le(&g, i);
                    let decayed = read_f32_le(&p, i) * decay;
                    let m_new = lerp(read_f32_le(&m, i), g, m_weight);
                    let v_new = lerp(read_f32_le(&v, i), g * g, v_weight);
                    let denom = (v_new / bias2).sqrt() + eps;
                    let update = step * (m_new / denom);
                    write_f32_le(&mut p, i, decayed + update);
                    write_f32_le(&mut m, i, m_new);
                    write_f32_le(&mut v, i, v_new);
                }
                write_vram(param, &p);
                write_vram(first, &m);
                write_vram(second, &v);
            }
            true
        }
        "fire_cuda_axpy_strided" => {
            // SAFETY: Matches `CudaContext::launch_axpy_strided` 8-arg ABI.
            let (
                Some(dst_ptr),
                Some(rhs_ptr),
                Some(dst_off),
                Some(rhs_off),
                Some(n),
                Some(meta),
                Some(alpha),
                Some(dt),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<Broadcast2Meta>(params, 5),
                    read_arg::<f32>(params, 6),
                    read_arg::<i32>(params, 7),
                )
            })
            else {
                return true;
            };
            if let (Some(mut dst), Some(rhs)) = (clone_vram(dst_ptr), clone_vram(rhs_ptr)) {
                for flat in 0..(n as usize) {
                    let (di, ri) = eval_broadcast2_coords(&meta, dst_off, rhs_off, flat);
                    let dv = load_float_elem(&dst, di, dt);
                    let rv = load_float_elem(&rhs, ri, dt);
                    store_float_elem(&mut dst, di, dt, dv + alpha * rv);
                }
                write_vram(dst_ptr, &dst);
            }
            true
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda::ops_dispatch::{new_mock_cuda_context, MockCudaContextGuard};

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn read_f32s(buf: &CudaBuffer) -> Vec<f32> {
        buf.read_to_host_bytes()
            .expect("d2h")
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    }

    fn check_adamw_f32_step(ctx: &super::super::CudaContext) -> FireResult<()> {
        let values: Vec<f32> = (0..259).map(|i| (i as f32 - 129.0) / 16.0).collect();
        let gradients: Vec<f32> = (0..259).map(|i| (i % 13 - 6) as f32 / 11.0).collect();
        let upload = |data: &[f32]| {
            ctx.alloc_from_bytes(&f32_bytes(data))
                .map(StorageBuffer::Cuda)
        };
        let read = |buf: &StorageBuffer| match buf {
            StorageBuffer::Cuda(buf) => read_f32s(buf),
            _ => unreachable!("CUDA fixture"),
        };
        let mut param = upload(&values)?;
        let grad = upload(&gradients)?;
        let mut first = upload(&vec![0.0; values.len()])?;
        let mut second = upload(&vec![0.0; values.len()])?;
        let alloc_calls = ctx.memory_stats().alloc_calls;

        assert!(matches!(
            crate::run_adamw_f32_cuda(
                &mut param,
                &grad,
                &mut first,
                &mut second,
                values.len() + 1,
                [1.0, 0.2, 0.01, 1.0, 1e-8, -0.01]
            ),
            Err(FireError::ShapeMismatch(_))
        ));
        assert!(matches!(
            crate::run_adamw_f32_cuda(
                &mut param,
                &grad,
                &mut first,
                &mut second,
                values.len(),
                [1.0, 0.2, 0.01, 0.0, 1e-8, -0.01]
            ),
            Err(FireError::InvalidArgument(_))
        ));
        assert_eq!(read(&param), values);
        assert_eq!(read(&first), vec![0.0; values.len()]);
        assert_eq!(read(&second), vec![0.0; values.len()]);

        let mut expected_param = values;
        let mut expected_first = vec![0.0_f32; expected_param.len()];
        let mut expected_second = vec![0.0_f32; expected_param.len()];
        // The second step uses different coefficients and exercises the other lerp branch.
        for coefficients in [
            [0.998, 0.2, 0.01, 0.01, 1e-8, -0.01],
            [0.999, 0.7, 0.05, 0.09, 1e-8, -0.02],
        ] {
            crate::run_adamw_f32_cuda(
                &mut param,
                &grad,
                &mut first,
                &mut second,
                expected_param.len(),
                coefficients,
            )?;
            ctx.synchronize()?;
            let [decay, first_weight, second_weight, bias2, eps, step] = coefficients;
            for (i, &g) in gradients.iter().enumerate() {
                expected_first[i] = (1.0 - first_weight) * expected_first[i] + first_weight * g;
                expected_second[i] =
                    (1.0 - second_weight) * expected_second[i] + second_weight * (g * g);
                let denom = (expected_second[i] / bias2).sqrt() + eps;
                expected_param[i] = expected_param[i] * decay + step * (expected_first[i] / denom);
            }
            for (buf, expected) in [
                (&param, &expected_param),
                (&first, &expected_first),
                (&second, &expected_second),
            ] {
                for (got, &expected) in read(buf).iter().zip(expected) {
                    assert!(
                        (got - expected).abs() <= 1e-6 * expected.abs().max(1.0),
                        "{got} vs {expected}"
                    );
                }
            }
            assert_eq!(read(&grad), gradients);
        }

        assert_eq!(ctx.memory_stats().alloc_calls, alloc_calls);
        Ok(())
    }

    #[test]
    fn cuda_adamw_f32_step_matches_reference_without_allocating() -> FireResult<()> {
        let ordinal = 917;
        let ctx = new_mock_cuda_context(ordinal)?;
        let _guard = MockCudaContextGuard::install(ordinal, ctx.clone());
        check_adamw_f32_step(&ctx)
    }

    #[test]
    #[ignore = "requires a real CUDA device and NVRTC"]
    fn cuda_adamw_f32_step_real_device_matches_reference_without_allocating() -> FireResult<()> {
        let ctx = crate::cuda::cuda_context_for_ordinal(0)?;
        check_adamw_f32_step(&ctx)
    }

    fn check_cuda_scalar_broadcast(ctx: &super::super::CudaContext) -> FireResult<()> {
        let shape = Shape::new(&[2, 1, 3]);
        let scalar_shape = Shape::new(&[1]);
        let scalar = StorageBuffer::Cuda(ctx.alloc_from_bytes(&f32_bytes(&[7.0, 15.0]))?);
        let data = StorageBuffer::Cuda(ctx.alloc_from_bytes(&f32_bytes(&[
            9.0,
            -0.0,
            f32::from_bits(1),
            -2.0,
            30.0,
            1.0,
            -8.0,
            12.0,
        ]))?);
        let scalar_strides = Strides::contiguous(&scalar_shape);
        let scalar_view = TensorView {
            buf: &scalar,
            shape: &scalar_shape,
            strides: &scalar_strides,
            offset: 1,
            dtype: DType::F32,
        };
        for layout in [[3, 3, 1], [4, 3, 1]] {
            let strides = Strides::new(&layout.map(|s| s as usize));
            let view = TensorView {
                buf: &data,
                shape: &shape,
                strides: &strides,
                offset: 1,
                dtype: DType::F32,
            };
            for (a, b, a_strides, b_strides) in [
                (view, scalar_view, layout, [0; 3]),
                (scalar_view, view, [0; 3], layout),
            ] {
                for op in [BinaryOp::Mul, BinaryOp::Div] {
                    let actual = ctx.run_binary_broadcast(op, a, b, &shape)?;
                    let mut generic = ctx.alloc_uninit(6 * 4)?;
                    ctx.launch_binary_broadcast(
                        ctx.require_cuda_buf_nc(&a, "scalar broadcast test", "a")?,
                        ctx.require_cuda_buf_nc(&b, "scalar broadcast test", "b")?,
                        &mut generic,
                        a.offset,
                        b.offset,
                        shape.dims(),
                        &a_strides,
                        &b_strides,
                        op,
                        a.dtype,
                    )?;
                    ctx.synchronize()?;
                    assert_eq!(actual.read_to_host_bytes()?, generic.read_to_host_bytes()?);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn cuda_scalar_broadcast_matches_generic_indexing() -> FireResult<()> {
        let ctx = new_mock_cuda_context(0)?;
        check_cuda_scalar_broadcast(&ctx)
    }

    #[test]
    #[ignore = "requires a real CUDA device and NVRTC"]
    fn cuda_scalar_broadcast_real_device_matches_generic_indexing() -> FireResult<()> {
        let ctx = crate::cuda::cuda_context_for_ordinal(0)?;
        check_cuda_scalar_broadcast(&ctx)
    }

    #[test]
    fn nanochat_cuda_kernels_end_to_end_on_mock_context() {
        let ctx = new_mock_cuda_context(0).expect("mock cuda");

        // 1. Broadcast binary: F32 [2, 3] + [1, 3] and I16 [2, 2] * [2, 1]
        let a_f = ctx
            .alloc_from_bytes(&f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
            .expect("a_f");
        let b_f = ctx
            .alloc_from_bytes(&f32_bytes(&[10.0, 20.0, 30.0]))
            .expect("b_f");
        let mut out_f = ctx.alloc_zeroed(6 * 4).expect("out_f");
        ctx.launch_binary_broadcast(
            &a_f,
            &b_f,
            &mut out_f,
            0,
            0,
            &[2, 3],
            &[3, 1],
            &[0, 1],
            BinaryOp::Add,
            DType::F32,
        )
        .expect("bcast add f32");
        assert_eq!(read_f32s(&out_f), vec![11.0, 22.0, 33.0, 14.0, 25.0, 36.0]);

        let a_i16 = ctx
            .alloc_from_bytes(
                &[-2i16, 3, 4, -5]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .expect("a_i16");
        let b_i16 = ctx
            .alloc_from_bytes(
                &[10i16, -2]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .expect("b_i16");
        let mut out_i16 = ctx.alloc_zeroed(4 * 2).expect("out_i16");
        ctx.launch_binary_broadcast(
            &a_i16,
            &b_i16,
            &mut out_i16,
            0,
            0,
            &[2, 2],
            &[2, 1],
            &[1, 0],
            BinaryOp::Mul,
            DType::I16,
        )
        .expect("bcast mul i16");
        let got_i16: Vec<i16> = out_i16
            .read_to_host_bytes()
            .expect("d2h")
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| i16::from_le_bytes(*c))
            .collect();
        assert_eq!(got_i16, vec![-20, 30, -8, 10]);

        // 2. Broadcast lerp_scalar & lerp_tensor
        let sh23 = Shape::new(&[2, 3]);
        let st23 = Strides::contiguous(&sh23);
        let sh13 = Shape::new(&[1, 3]);
        let st13 = Strides::contiguous(&sh13);
        let sa = StorageBuffer::Cuda(a_f);
        let sb = StorageBuffer::Cuda(b_f);
        let va = TensorView {
            buf: &sa,
            shape: &sh23,
            strides: &st23,
            offset: 0,
            dtype: DType::F32,
        };
        let vb = TensorView {
            buf: &sb,
            shape: &sh13,
            strides: &st13,
            offset: 0,
            dtype: DType::F32,
        };
        let lerp_s = ctx.run_lerp_scalar(va, vb, 1.0).expect("lerp scalar");
        assert_eq!(read_f32s(&lerp_s), vec![10.0, 20.0, 30.0, 10.0, 20.0, 30.0]);
        let w_sb = StorageBuffer::Cuda(
            ctx.alloc_from_bytes(&f32_bytes(&[0.5, 0.0, 1.0]))
                .expect("w"),
        );
        let vw = TensorView {
            buf: &w_sb,
            shape: &sh13,
            strides: &st13,
            offset: 0,
            dtype: DType::F32,
        };
        let lerp_t = ctx.run_lerp_tensor(va, vb, vw).expect("lerp tensor");
        assert_eq!(read_f32s(&lerp_t), vec![5.5, 2.0, 30.0, 7.0, 5.0, 30.0]);

        // 3. Clamp forward & backward (including NaN and min > max)
        let sh4 = Shape::new(&[4]);
        let st4 = Strides::contiguous(&sh4);
        let cx_sb = StorageBuffer::Cuda(
            ctx.alloc_from_bytes(&f32_bytes(&[-2.0, 0.5, 3.0, f32::NAN]))
                .expect("cx"),
        );
        let cgo_sb = StorageBuffer::Cuda(
            ctx.alloc_from_bytes(&f32_bytes(&[1.0, 2.0, 3.0, 4.0]))
                .expect("cgo"),
        );
        let vcx = TensorView {
            buf: &cx_sb,
            shape: &sh4,
            strides: &st4,
            offset: 0,
            dtype: DType::F32,
        };
        let vcgo = TensorView {
            buf: &cgo_sb,
            shape: &sh4,
            strides: &st4,
            offset: 0,
            dtype: DType::F32,
        };
        let cl = read_f32s(&ctx.run_clamp(vcx, Some(0.0), Some(2.0)).expect("clamp"));
        assert_eq!(cl[0], 0.0);
        assert_eq!(cl[1], 0.5);
        assert_eq!(cl[2], 2.0);
        assert!(cl[3].is_nan());
        let cl_inv = read_f32s(
            &ctx.run_clamp(vcx, Some(5.0), Some(1.0))
                .expect("clamp min>max"),
        );
        assert_eq!(&cl_inv[..3], &[1.0, 1.0, 1.0]);
        assert!(cl_inv[3].is_nan());
        let cl_bwd = read_f32s(
            &ctx.run_clamp_backward(vcgo, vcx, Some(0.0), Some(2.0))
                .expect("clamp bwd"),
        );
        assert_eq!(cl_bwd, vec![0.0, 2.0, 0.0, 0.0]);

        // 4. Cross-entropy ext forward, backward, count_valid_targets, & OOB err_flag
        let sh_l = Shape::new(&[2, 3]);
        let st_l = Strides::contiguous(&sh_l);
        let sh_t = Shape::new(&[2]);
        let st_t = Strides::contiguous(&sh_t);
        let logits_sb = StorageBuffer::Cuda(
            ctx.alloc_from_bytes(&f32_bytes(&[0.0, 0.0, 0.0, 1.0, 2.0, 3.0]))
                .expect("logits"),
        );
        let targets_sb = StorageBuffer::Cuda(
            ctx.alloc_from_bytes(
                &[1i64, -100i64]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .expect("targets"),
        );
        let vl = TensorView {
            buf: &logits_sb,
            shape: &sh_l,
            strides: &st_l,
            offset: 0,
            dtype: DType::F32,
        };
        let vt = TensorView {
            buf: &targets_sb,
            shape: &sh_t,
            strides: &st_t,
            offset: 0,
            dtype: DType::I64,
        };
        assert_eq!(ctx.run_count_valid_targets(vt, -100).expect("valid"), 1);
        let opts = CrossEntropyOpts {
            ignore_index: -100,
            reduction: ReductionMode::Mean,
            label_smoothing: 0.0,
        };
        let (ce_sh, ce_buf) = ctx.run_cross_entropy_ext(vl, vt, opts).expect("ce fwd");
        assert_eq!(ce_sh, Shape::scalar());
        assert!((read_f32s(&ce_buf)[0] - 3.0f32.ln()).abs() < 1e-5);
        let go_sc_sh = Shape::scalar();
        let go_sc_st = Strides::contiguous(&go_sc_sh);
        let go_sc_sb =
            StorageBuffer::Cuda(ctx.alloc_from_bytes(&f32_bytes(&[1.0])).expect("go_sc"));
        let vgo_sc = TensorView {
            buf: &go_sc_sb,
            shape: &go_sc_sh,
            strides: &go_sc_st,
            offset: 0,
            dtype: DType::F32,
        };
        let ce_bwd = read_f32s(
            &ctx.run_cross_entropy_ext_backward_scaled(vgo_sc, vl, vt, opts, 1.0)
                .expect("ce bwd"),
        );
        assert!((ce_bwd[0] - 1.0 / 3.0).abs() < 1e-5);
        assert!((ce_bwd[1] + 2.0 / 3.0).abs() < 1e-5);
        assert_eq!(&ce_bwd[3..6], &[0.0, 0.0, 0.0]);

        let oob_sb = StorageBuffer::Cuda(
            ctx.alloc_from_bytes(
                &[0i32, 99i32]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .expect("oob"),
        );
        let voob = TensorView {
            buf: &oob_sb,
            shape: &sh_t,
            strides: &st_t,
            offset: 0,
            dtype: DType::I32,
        };
        assert!(matches!(
            ctx.run_cross_entropy_ext(vl, voob, opts),
            Err(FireError::OutOfBounds(_))
        ));

        // 5. RMSNorm backward
        let sh_w = Shape::new(&[3]);
        let st_w = Strides::contiguous(&sh_w);
        let w_rms_sb = StorageBuffer::Cuda(
            ctx.alloc_from_bytes(&f32_bytes(&[1.0, 1.0, 1.0]))
                .expect("w_rms"),
        );
        let vw_rms = TensorView {
            buf: &w_rms_sb,
            shape: &sh_w,
            strides: &st_w,
            offset: 0,
            dtype: DType::F32,
        };
        let (gx_rms, gw_rms) = ctx
            .run_rms_norm_backward(va, va, Some(vw_rms), 1e-5)
            .expect("rms bwd");
        assert_eq!(read_f32s(&gx_rms).len(), 6);
        assert_eq!(read_f32s(gw_rms.as_ref().expect("gw")).len(), 3);

        // 6. Unary backward (Relu, Abs, Gelu, Silu)
        let ub_relu = read_f32s(
            &ctx.run_unary_backward(UnaryOp::Relu, vcgo, vcx)
                .expect("relu bwd"),
        );
        assert_eq!(ub_relu, vec![0.0, 2.0, 3.0, 4.0]);

        // 7. Embedding forward & backward
        let emb_idx_sb = StorageBuffer::Cuda(
            ctx.alloc_from_bytes(
                &[1i32, 0i32]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .expect("emb_idx"),
        );
        let v_emb_idx = TensorView {
            buf: &emb_idx_sb,
            shape: &sh_t,
            strides: &st_t,
            offset: 0,
            dtype: DType::I32,
        };
        let (emb_sh, emb_out) = ctx.run_embedding(va, v_emb_idx).expect("emb fwd");
        assert_eq!(emb_sh, Shape::new(&[2, 3]));
        assert_eq!(read_f32s(&emb_out), vec![4.0, 5.0, 6.0, 1.0, 2.0, 3.0]);
        let emb_gw = ctx
            .run_embedding_backward(va, v_emb_idx, 2, 3)
            .expect("emb bwd");
        assert_eq!(read_f32s(&emb_gw), vec![4.0, 5.0, 6.0, 1.0, 2.0, 3.0]);

        // 8. RoPE forward -> backward must recover input (orthogonal rotation)
        let sh_r = Shape::new(&[1, 2, 3, 4]);
        let st_r = Strides::contiguous(&sh_r);
        let rope_vals: Vec<f32> = (1..=24).map(|i| i as f32 * 0.25).collect();
        let rope_sb = StorageBuffer::Cuda(
            ctx.alloc_from_bytes(&f32_bytes(&rope_vals))
                .expect("rope_x"),
        );
        let v_rope = TensorView {
            buf: &rope_sb,
            shape: &sh_r,
            strides: &st_r,
            offset: 0,
            dtype: DType::F32,
        };
        let rope_y = ctx.run_apply_rope(v_rope, 10_000.0, 5).expect("rope fwd");
        let rope_y_sb = StorageBuffer::Cuda(rope_y);
        let v_rope_y = TensorView {
            buf: &rope_y_sb,
            shape: &sh_r,
            strides: &st_r,
            offset: 0,
            dtype: DType::F32,
        };
        let rope_x_rec = read_f32s(
            &ctx.run_apply_rope_backward(v_rope_y, 10_000.0, 5)
                .expect("rope bwd"),
        );
        for (a, b) in rope_vals.iter().zip(rope_x_rec.iter()) {
            assert!((a - b).abs() < 1e-4, "rope inverse mismatch {a} vs {b}");
        }

        // 9. Strided mutators: fill, copy_into, axpy
        let mut dst = ctx.alloc_zeroed(6 * 4).expect("dst");
        let slice_sh = Shape::new(&[2, 2]);
        let slice_st = Strides::new(&[3, 1]);
        ctx.run_fill_strided(&mut dst, &slice_sh, &slice_st, 1, DType::F32, 7.0)
            .expect("fill strided");
        assert_eq!(read_f32s(&dst), vec![0.0, 7.0, 7.0, 0.0, 7.0, 7.0]);

        let src_dense = ctx
            .alloc_from_bytes(&f32_bytes(&[1.0, 2.0, 3.0, 4.0]))
            .expect("src_dense");
        ctx.launch_copy_into_strided(&mut dst, &slice_sh, &slice_st, 1, 4, &src_dense, 0)
            .expect("copy_into strided");
        assert_eq!(read_f32s(&dst), vec![0.0, 1.0, 2.0, 0.0, 3.0, 4.0]);

        let rhs_sb = StorageBuffer::Cuda(src_dense);
        let rhs_st = Strides::contiguous(&slice_sh);
        let vrhs = TensorView {
            buf: &rhs_sb,
            shape: &slice_sh,
            strides: &rhs_st,
            offset: 0,
            dtype: DType::F32,
        };
        ctx.launch_axpy_strided(&mut dst, &slice_sh, &slice_st, 1, DType::F32, vrhs, 2.0)
            .expect("axpy strided");
        assert_eq!(read_f32s(&dst), vec![0.0, 3.0, 6.0, 0.0, 9.0, 12.0]);
    }
}
