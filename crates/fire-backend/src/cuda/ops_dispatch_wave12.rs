//! Wave 12 CUDA runtime dispatch helpers on [`crate::cuda::CudaContext`] for the 18 extended
//! standalone NVRTC kernels (21 public `run_wave12_*` entry points matching `RocmContext`).

use std::ffi::c_void;

use fire_types::{DType, FireError, FireResult, Shape, Strides};

use crate::cpu::dropin_ops::{
    run_dropin_pred, run_kthvalue_dim, run_median_dim, run_mode_dim, run_nan_reduce_dim,
    run_quantile_dim, run_scatter_reduce, run_scatter_reduce_backward, run_segment_reduce,
    run_segment_reduce_backward,
};
use crate::cpu::elementwise::run_nan_to_num;
use crate::cpu::grid_pool_adv::{
    run_affine_grid, run_grid_sample, run_grid_sample_backward, validate_affine_grid,
    validate_grid_sample, validate_grid_sample_backward,
};
use crate::cpu::reduce::reduce_output_shape;
use crate::cpu::spatial_ext::{
    cpu_conv3d, cpu_conv_transpose2d, cpu_csr_spmm, validate_conv3d, validate_conv_transpose2d,
    Conv3dParams, ConvTranspose2dParams,
};
use crate::cpu::surface_ops::{
    run_addcdiv, run_addcmul, run_amax, run_amax_amin_backward, run_amin, run_logsumexp, run_prod,
    run_prod_backward,
};
use crate::cpu::{read_float_at, write_float_at};
use crate::cuda::kernels::cuda_float_dtype_code;
use crate::cuda::kernels_wave12::{
    CUDA_WAVE12_AMAX_AMIN_BWD_SRC, CUDA_WAVE12_AMAX_AMIN_FWD_SRC, CUDA_WAVE12_BINARY_FUSED_SRC,
    CUDA_WAVE12_CONV3D_FWD_SRC, CUDA_WAVE12_CONV_TRANSPOSE2D_FWD_SRC, CUDA_WAVE12_FFT_SPMM_SRC,
    CUDA_WAVE12_GRID_SAMPLE_SRC, CUDA_WAVE12_LOGSUMEXP_BWD_SRC, CUDA_WAVE12_LOGSUMEXP_FWD_SRC,
    CUDA_WAVE12_NAN_REDUCE_SRC, CUDA_WAVE12_ORDER_STATS_SRC, CUDA_WAVE12_PROD_BWD_SRC,
    CUDA_WAVE12_PROD_FWD_SRC, CUDA_WAVE12_SCATTER_REDUCE_BWD_SRC,
    CUDA_WAVE12_SCATTER_REDUCE_FWD_SRC, CUDA_WAVE12_SEGMENT_REDUCE_BWD_SRC,
    CUDA_WAVE12_SEGMENT_REDUCE_FWD_SRC, CUDA_WAVE12_UNARY_PRED_SRC,
};
use crate::cuda::kernels_wave13::{cuda_wave13_dtype17_code, CUDA_WAVE13_RENORM_LP_SRC};
use crate::cuda::pool::CudaBuffer;
use crate::dispatch_adv_vision::{GridSampleMode, GridSamplePaddingMode};
use crate::dispatch_dropin::{DropinPredOp, QuantileInterp, ScatterReduceMode, SegmentReduceMode};
use crate::{cpu_pool, rebind_view, StorageBuffer, TensorView};

const BLOCK_1D: u32 = 256;

// ============================================================================
// Private Buffer, Validation, & Argument Helpers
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
fn grid_1d(total: usize, op: &str) -> FireResult<[u32; 3]> {
    let bx = usize::try_from(BLOCK_1D)
        .map_err(|_| FireError::InvalidArgument(format!("{op}: invalid 1D block size")))?;
    let blocks = total.div_ceil(bx);
    let gx = u32::try_from(blocks).map_err(|_| {
        FireError::InvalidArgument(format!(
            "{op}: 1D grid dimension {blocks} overflows u32 for {total} work items"
        ))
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

#[inline]
fn validate_strided_cuda_bounds(
    buf: &CudaBuffer,
    view: &TensorView<'_>,
    op: &str,
    label: &str,
) -> FireResult<()> {
    let numel = view.shape.checked_numel()?;
    if numel == 0 {
        return Ok(());
    }
    let dims = view.shape.dims();
    let strides = view.strides.as_slice();
    if dims.len() != strides.len() {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: '{label}' shape rank {} does not match strides len {}",
            dims.len(),
            strides.len()
        )));
    }
    let mut max_elem = view.offset;
    for (&d, &s) in dims.iter().zip(strides.iter()) {
        if d > 1 {
            let span = (d - 1).checked_mul(s).ok_or_else(|| {
                FireError::OutOfBounds(format!("{op}: '{label}' stride span overflow"))
            })?;
            max_elem = max_elem.checked_add(span).ok_or_else(|| {
                FireError::OutOfBounds(format!("{op}: '{label}' max element offset overflow"))
            })?;
        }
    }
    let req_elems = max_elem.checked_add(1).ok_or_else(|| {
        FireError::OutOfBounds(format!("{op}: '{label}' required element count overflow"))
    })?;
    let req_bytes = checked_elem_bytes(req_elems, view.dtype.byte_size(), op, label)?;
    ensure_buf_capacity(buf, req_bytes, op, label)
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
fn axis_layout(shape: &Shape, dim: usize, op: &str) -> FireResult<(usize, usize, usize)> {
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
fn u64_slice_to_le_bytes(vals: &[u64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len().saturating_mul(8));
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

#[inline]
fn decode_grid_sample_mode(mode: u32, op: &str) -> FireResult<GridSampleMode> {
    match mode {
        0 => Ok(GridSampleMode::Bilinear),
        1 => Ok(GridSampleMode::Nearest),
        2 => Ok(GridSampleMode::Bicubic),
        other => Err(FireError::InvalidArgument(format!(
            "{op}: invalid grid_sample mode code {other} (expected 0=bilinear, 1=nearest, 2=bicubic)"
        ))),
    }
}

#[inline]
fn decode_grid_sample_padding(padding_mode: u32, op: &str) -> FireResult<GridSamplePaddingMode> {
    match padding_mode {
        0 => Ok(GridSamplePaddingMode::Zeros),
        1 => Ok(GridSamplePaddingMode::Border),
        2 => Ok(GridSamplePaddingMode::Reflection),
        other => Err(FireError::InvalidArgument(format!(
            "{op}: invalid grid_sample padding_mode code {other} (expected 0=zeros, 1=border, 2=reflection)"
        ))),
    }
}

#[inline]
fn is_mock_cuda(ctx: &super::CudaContext) -> bool {
    ctx.device_name().starts_with("Mock CUDA")
}

#[inline]
fn cuda_buf_to_cpu_storage(buf: &CudaBuffer) -> FireResult<StorageBuffer> {
    let bytes = buf.read_to_host_bytes()?;
    Ok(StorageBuffer::Cpu(cpu_pool().alloc_from_bytes(&bytes)?))
}

#[inline]
fn cuda_view_to_cpu(view: TensorView<'_>) -> FireResult<StorageBuffer> {
    let StorageBuffer::Cuda(buf) = view.buf else {
        return Err(FireError::DeviceMismatch(format!(
            "cuda_view_to_cpu: expected Device::Cuda storage, got {}",
            view.buf.device()
        )));
    };
    cuda_buf_to_cpu_storage(buf)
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

fn read_host_i64_indices(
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

#[allow(clippy::too_many_arguments)]
fn validate_host_csr_indices(
    crow_buf: &CudaBuffer,
    crow_off: usize,
    crow_dtype: DType,
    col_buf: &CudaBuffer,
    col_off: usize,
    col_dtype: DType,
    m: usize,
    k: usize,
    nnz: usize,
    op: &str,
) -> FireResult<()> {
    let crow = read_host_i64_indices(crow_buf, crow_off, m + 1, crow_dtype, op, "crow_indices")?;
    let nnz_u64 = checked_u64(nnz, op, "nnz")?;
    if crow[0] != 0 || crow[m] < 0 || (crow[m] as u64) != nnz_u64 {
        return Err(FireError::InvalidArgument(format!(
            "{op}: crow_indices must start at 0 and end at nnz={nnz}, got crow[0]={}, crow[{m}]={}",
            crow[0], crow[m]
        )));
    }
    for r in 0..m {
        let s = crow[r];
        let e = crow[r + 1];
        if s < 0 || e < s || (e as u64) > nnz_u64 {
            return Err(FireError::InvalidArgument(format!(
                "{op}: non-monotonic or out-of-range crow_indices [{s}, {e}) at row {r} for nnz={nnz}"
            )));
        }
    }
    if nnz > 0 {
        let k_u64 = checked_u64(k, op, "k")?;
        let cols = read_host_i64_indices(col_buf, col_off, nnz, col_dtype, op, "col_indices")?;
        for (p, &c) in cols.iter().enumerate() {
            if c < 0 || (c as u64) >= k_u64 {
                return Err(FireError::OutOfBounds(format!(
                    "{op}: col_indices[{p}]={c} out of bounds for K={k}"
                )));
            }
        }
    }
    Ok(())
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

fn mock_fft1d(
    x_buf: &CudaBuffer,
    x_off: usize,
    layout: (usize, usize, usize),
    x_dtype: DType,
    inverse: bool,
    norm_scale: f64,
    out: &mut CudaBuffer,
) -> FireResult<()> {
    let (outer, axis_len, inner) = layout;
    let total = outer * axis_len * inner;
    let x_bytes = x_buf.read_to_host_bytes()?;
    let mut dst = vec![0u8; out.len()];
    let sign = if inverse { 1.0f64 } else { -1.0f64 };
    let inv_n = 1.0f64 / (axis_len as f64);
    let is_complex = x_dtype == DType::Complex64;

    for gid in 0..total {
        let i = gid % inner;
        let tmp = gid / inner;
        let k = tmp % axis_len;
        let o = tmp / axis_len;
        let slice_base = x_off + o * axis_len * inner + i;

        let mut acc_re = 0.0f64;
        let mut acc_im = 0.0f64;
        for n_idx in 0..axis_len {
            let src_elem = slice_base + n_idx * inner;
            let (xr, xi) = if is_complex {
                let b = src_elem * 8;
                let sl = x_bytes.get(b..b + 8).ok_or_else(|| {
                    FireError::OutOfBounds(format!(
                        "mock_fft1d: complex element {src_elem} out of bounds for {} bytes",
                        x_bytes.len()
                    ))
                })?;
                (
                    f64::from(f32::from_le_bytes([sl[0], sl[1], sl[2], sl[3]])),
                    f64::from(f32::from_le_bytes([sl[4], sl[5], sl[6], sl[7]])),
                )
            } else {
                (f64::from(read_float_at(&x_bytes, x_dtype, src_elem)?), 0.0)
            };
            let kn_mod = (k * n_idx) % axis_len;
            let angle = sign * std::f64::consts::TAU * ((kn_mod as f64) * inv_n);
            let (ws, wc) = angle.sin_cos();
            acc_re += xr * wc - xi * ws;
            acc_im += xr * ws + xi * wc;
        }
        let d = gid * 8;
        dst[d..d + 4].copy_from_slice(&((acc_re * norm_scale) as f32).to_le_bytes());
        dst[d + 4..d + 8].copy_from_slice(&((acc_im * norm_scale) as f32).to_le_bytes());
    }
    out.write_from_host_bytes(&dst)
}

// ============================================================================
// Wave 12 `CudaContext` Dispatch Methods (21 Public Methods)
// ============================================================================

impl super::CudaContext {
    #[inline]
    fn require_cuda_buf<'a>(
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

    fn ensure_contiguous_cuda<'a>(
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

    fn check_oob_flag(&self, oob_flag: &CudaBuffer, op: &str, dim_size: usize) -> FireResult<()> {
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

    /// 15. Direct NCDHW 3D convolution forward with stride, padding, dilation, groups, and bias.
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
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "run_wave12_conv3d_fwd";
        let params = Conv3dParams {
            stride,
            padding,
            dilation,
            groups,
        };
        let out_shape = validate_conv3d(&input, &weight, bias.as_ref(), params)?;
        let mut dtype_code = cuda_float_dtype_code(input.dtype)?;

        let (x_buf, x_off_sz) = self.ensure_contiguous_cuda(input, OP, "input")?;
        let (w_buf, w_off_sz) = self.ensure_contiguous_cuda(weight, OP, "weight")?;
        let b_pair = match bias {
            Some(bv) => Some(self.ensure_contiguous_cuda(bv, OP, "bias")?),
            None => None,
        };

        let out_numel = out_shape.checked_numel()?;
        let out_bytes = checked_elem_bytes(out_numel, input.dtype.byte_size(), OP, "out")?;
        let mut out = self.pool.alloc_uninit(out_bytes)?;
        if out_numel == 0 {
            return Ok(out);
        }

        let xd = input.shape.dims();
        let wd = weight.shape.dims();
        let od = out_shape.dims();
        let grid = grid_1d(out_numel, OP)?;

        let mut x_ptr = x_buf.device_ptr();
        let mut w_ptr = w_buf.device_ptr();
        let mut b_ptr = b_pair.as_ref().map_or(0u64, |(b, _)| b.device_ptr());
        let mut out_ptr = out.device_ptr();
        let mut x_off = checked_u64(x_off_sz, OP, "x_off")?;
        let mut w_off = checked_u64(w_off_sz, OP, "w_off")?;
        let mut b_off = checked_u64(b_pair.as_ref().map_or(0, |(_, o)| *o), OP, "b_off")?;
        let mut has_bias = i32::from(b_pair.is_some());
        let mut n_u32 = checked_u32(xd[0], OP, "N")?;
        let mut c_in_u32 = checked_u32(xd[1], OP, "C_in")?;
        let mut d_in_u32 = checked_u32(xd[2], OP, "D_in")?;
        let mut h_in_u32 = checked_u32(xd[3], OP, "H_in")?;
        let mut w_in_u32 = checked_u32(xd[4], OP, "W_in")?;
        let mut c_out_u32 = checked_u32(wd[0], OP, "C_out")?;
        let mut kd_u32 = checked_u32(wd[2], OP, "K_d")?;
        let mut kh_u32 = checked_u32(wd[3], OP, "K_h")?;
        let mut kw_u32 = checked_u32(wd[4], OP, "K_w")?;
        let mut d_out_u32 = checked_u32(od[2], OP, "D_out")?;
        let mut h_out_u32 = checked_u32(od[3], OP, "H_out")?;
        let mut w_out_u32 = checked_u32(od[4], OP, "W_out")?;
        let mut sd_u32 = checked_u32(stride[0], OP, "sd")?;
        let mut sh_u32 = checked_u32(stride[1], OP, "sh")?;
        let mut sw_u32 = checked_u32(stride[2], OP, "sw")?;
        let mut pd_u32 = checked_u32(padding[0], OP, "pd")?;
        let mut ph_u32 = checked_u32(padding[1], OP, "ph")?;
        let mut pw_u32 = checked_u32(padding[2], OP, "pw")?;
        let mut dd_u32 = checked_u32(dilation[0], OP, "dd")?;
        let mut dh_u32 = checked_u32(dilation[1], OP, "dh")?;
        let mut dw_u32 = checked_u32(dilation[2], OP, "dw")?;
        let mut groups_u32 = checked_u32(groups, OP, "groups")?;

        let mut args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut w_ptr),
            arg_ptr(&mut b_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut w_off),
            arg_ptr(&mut b_off),
            arg_ptr(&mut has_bias),
            arg_ptr(&mut n_u32),
            arg_ptr(&mut c_in_u32),
            arg_ptr(&mut d_in_u32),
            arg_ptr(&mut h_in_u32),
            arg_ptr(&mut w_in_u32),
            arg_ptr(&mut c_out_u32),
            arg_ptr(&mut kd_u32),
            arg_ptr(&mut kh_u32),
            arg_ptr(&mut kw_u32),
            arg_ptr(&mut d_out_u32),
            arg_ptr(&mut h_out_u32),
            arg_ptr(&mut w_out_u32),
            arg_ptr(&mut sd_u32),
            arg_ptr(&mut sh_u32),
            arg_ptr(&mut sw_u32),
            arg_ptr(&mut pd_u32),
            arg_ptr(&mut ph_u32),
            arg_ptr(&mut pw_u32),
            arg_ptr(&mut dd_u32),
            arg_ptr(&mut dh_u32),
            arg_ptr(&mut dw_u32),
            arg_ptr(&mut groups_u32),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: All buffers belong to `self.pool` with validated shapes and capacities; `b_ptr`
        // is never read when `has_bias == 0`; `args` matches `fire_cuda_wave12_conv3d_fwd` ABI.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_wave12_conv3d_fwd",
                CUDA_WAVE12_CONV3D_FWD_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        if is_mock_cuda(self) {
            let hx = cuda_view_to_cpu(input)?;
            let hw = cuda_view_to_cpu(weight)?;
            let hb = match bias {
                Some(bv) => Some(cuda_view_to_cpu(bv)?),
                None => None,
            };
            let bv = bias.zip(hb.as_ref()).map(|(b, buf)| rebind_view(b, buf));
            let (_, cpu_out) = cpu_conv3d(
                cpu_pool(),
                rebind_view(input, &hx),
                rebind_view(weight, &hw),
                bv,
                params,
            )?;
            out.write_from_host_bytes(cpu_out.as_slice())?;
        }
        Ok(out)
    }

    /// 16. Transposed NCHW 2D convolution forward with stride, padding, output_padding, dilation,
    ///     groups, and optional bias.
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
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "run_wave12_conv_transpose2d_fwd";
        let params = ConvTranspose2dParams {
            stride,
            padding,
            output_padding,
            dilation,
            groups,
        };
        let out_shape = validate_conv_transpose2d(&input, &weight, bias.as_ref(), params)?;
        let mut dtype_code = cuda_float_dtype_code(input.dtype)?;

        let (x_buf, x_off_sz) = self.ensure_contiguous_cuda(input, OP, "input")?;
        let (w_buf, w_off_sz) = self.ensure_contiguous_cuda(weight, OP, "weight")?;
        let b_pair = match bias {
            Some(bv) => Some(self.ensure_contiguous_cuda(bv, OP, "bias")?),
            None => None,
        };

        let out_numel = out_shape.checked_numel()?;
        let out_bytes = checked_elem_bytes(out_numel, input.dtype.byte_size(), OP, "out")?;
        let mut out = self.pool.alloc_uninit(out_bytes)?;
        if out_numel == 0 {
            return Ok(out);
        }

        let xd = input.shape.dims();
        let wd = weight.shape.dims();
        let od = out_shape.dims();
        let grid = grid_1d(out_numel, OP)?;

        let mut x_ptr = x_buf.device_ptr();
        let mut w_ptr = w_buf.device_ptr();
        let mut b_ptr = b_pair.as_ref().map_or(0u64, |(b, _)| b.device_ptr());
        let mut out_ptr = out.device_ptr();
        let mut x_off = checked_u64(x_off_sz, OP, "x_off")?;
        let mut w_off = checked_u64(w_off_sz, OP, "w_off")?;
        let mut b_off = checked_u64(b_pair.as_ref().map_or(0, |(_, o)| *o), OP, "b_off")?;
        let mut has_bias = i32::from(b_pair.is_some());
        let mut n_u32 = checked_u32(xd[0], OP, "N")?;
        let mut c_in_u32 = checked_u32(xd[1], OP, "C_in")?;
        let mut h_in_u32 = checked_u32(xd[2], OP, "H_in")?;
        let mut w_in_u32 = checked_u32(xd[3], OP, "W_in")?;
        let mut c_out_u32 = checked_u32(od[1], OP, "C_out")?;
        let mut kh_u32 = checked_u32(wd[2], OP, "K_h")?;
        let mut kw_u32 = checked_u32(wd[3], OP, "K_w")?;
        let mut h_out_u32 = checked_u32(od[2], OP, "H_out")?;
        let mut w_out_u32 = checked_u32(od[3], OP, "W_out")?;
        let mut sh_u32 = checked_u32(stride[0], OP, "sh")?;
        let mut sw_u32 = checked_u32(stride[1], OP, "sw")?;
        let mut ph_u32 = checked_u32(padding[0], OP, "ph")?;
        let mut pw_u32 = checked_u32(padding[1], OP, "pw")?;
        let mut dh_u32 = checked_u32(dilation[0], OP, "dh")?;
        let mut dw_u32 = checked_u32(dilation[1], OP, "dw")?;
        let mut groups_u32 = checked_u32(groups, OP, "groups")?;

        let mut args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut w_ptr),
            arg_ptr(&mut b_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut w_off),
            arg_ptr(&mut b_off),
            arg_ptr(&mut has_bias),
            arg_ptr(&mut n_u32),
            arg_ptr(&mut c_in_u32),
            arg_ptr(&mut h_in_u32),
            arg_ptr(&mut w_in_u32),
            arg_ptr(&mut c_out_u32),
            arg_ptr(&mut kh_u32),
            arg_ptr(&mut kw_u32),
            arg_ptr(&mut h_out_u32),
            arg_ptr(&mut w_out_u32),
            arg_ptr(&mut sh_u32),
            arg_ptr(&mut sw_u32),
            arg_ptr(&mut ph_u32),
            arg_ptr(&mut pw_u32),
            arg_ptr(&mut dh_u32),
            arg_ptr(&mut dw_u32),
            arg_ptr(&mut groups_u32),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: All buffers belong to `self.pool` with validated shapes and capacities; `b_ptr`
        // is never read when `has_bias == 0`; `args` matches `fire_cuda_wave12_conv_transpose2d_fwd`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_wave12_conv_transpose2d_fwd",
                CUDA_WAVE12_CONV_TRANSPOSE2D_FWD_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        if is_mock_cuda(self) {
            let hx = cuda_view_to_cpu(input)?;
            let hw = cuda_view_to_cpu(weight)?;
            let hb = match bias {
                Some(bv) => Some(cuda_view_to_cpu(bv)?),
                None => None,
            };
            let bv = bias.zip(hb.as_ref()).map(|(b, buf)| rebind_view(b, buf));
            let (_, cpu_out) = cpu_conv_transpose2d(
                cpu_pool(),
                rebind_view(input, &hx),
                rebind_view(weight, &hw),
                bv,
                params,
            )?;
            out.write_from_host_bytes(cpu_out.as_slice())?;
        }
        Ok(out)
    }

    /// 17. 4D/5D `grid_sample` forward (`mode`: `0=bilinear, 1=nearest, 2=bicubic`,
    ///     `padding_mode`: `0=zeros, 1=border, 2=reflection`).
    pub fn run_wave12_grid_sample_fwd(
        &self,
        input: TensorView<'_>,
        grid: TensorView<'_>,
        mode: u32,
        padding_mode: u32,
        align_corners: bool,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "run_wave12_grid_sample_fwd";
        let gs_mode = decode_grid_sample_mode(mode, OP)?;
        let gs_pad = decode_grid_sample_padding(padding_mode, OP)?;
        let out_shape = validate_grid_sample(&input, &grid, gs_mode, gs_pad, align_corners)?;
        let mut dtype_code = cuda_float_dtype_code(input.dtype)?;

        let (in_buf, in_off_sz) = self.ensure_contiguous_cuda(input, OP, "input")?;
        let (gr_buf, gr_off_sz) = self.ensure_contiguous_cuda(grid, OP, "grid")?;

        let out_numel = out_shape.checked_numel()?;
        let out_bytes = checked_elem_bytes(out_numel, input.dtype.byte_size(), OP, "out")?;
        let mut out = self.pool.alloc_uninit(out_bytes)?;
        if out_numel == 0 {
            return Ok(out);
        }

        let is_5d_bool = input.shape.rank() == 5;
        let in_d = input.shape.dims();
        let gr_d = grid.shape.dims();
        let (n, c, d_in, h_in, w_in, d_out, h_out, w_out) = if is_5d_bool {
            (
                in_d[0], in_d[1], in_d[2], in_d[3], in_d[4], gr_d[1], gr_d[2], gr_d[3],
            )
        } else {
            (in_d[0], in_d[1], 1, in_d[2], in_d[3], 1, gr_d[1], gr_d[2])
        };

        let launch_grid = grid_1d(out_numel, OP)?;
        let mut in_ptr = in_buf.device_ptr();
        let mut gr_ptr = gr_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut in_off = checked_u64(in_off_sz, OP, "inp_off")?;
        let mut gr_off = checked_u64(gr_off_sz, OP, "grid_off")?;
        let mut n_u32 = checked_u32(n, OP, "N")?;
        let mut c_u32 = checked_u32(c, OP, "C")?;
        let mut di_u32 = checked_u32(d_in, OP, "D_in")?;
        let mut hi_u32 = checked_u32(h_in, OP, "H_in")?;
        let mut wi_u32 = checked_u32(w_in, OP, "W_in")?;
        let mut do_u32 = checked_u32(d_out, OP, "D_out")?;
        let mut ho_u32 = checked_u32(h_out, OP, "H_out")?;
        let mut wo_u32 = checked_u32(w_out, OP, "W_out")?;
        let mut mode_u32 = mode;
        let mut pad_u32 = padding_mode;
        let mut ac_i32 = i32::from(align_corners);
        let mut is_5d_i32 = i32::from(is_5d_bool);

        let mut args = [
            arg_ptr(&mut in_ptr),
            arg_ptr(&mut gr_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut in_off),
            arg_ptr(&mut gr_off),
            arg_ptr(&mut n_u32),
            arg_ptr(&mut c_u32),
            arg_ptr(&mut di_u32),
            arg_ptr(&mut hi_u32),
            arg_ptr(&mut wi_u32),
            arg_ptr(&mut do_u32),
            arg_ptr(&mut ho_u32),
            arg_ptr(&mut wo_u32),
            arg_ptr(&mut mode_u32),
            arg_ptr(&mut pad_u32),
            arg_ptr(&mut ac_i32),
            arg_ptr(&mut is_5d_i32),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: All buffers belong to `self.pool` with validated shapes and capacities; `args`
        // matches `fire_cuda_wave12_grid_sample_fwd` ABI exactly.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_wave12_grid_sample_fwd",
                CUDA_WAVE12_GRID_SAMPLE_SRC,
                &[],
                launch_grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        if is_mock_cuda(self) {
            let h_in = cuda_view_to_cpu(input)?;
            let h_gr = cuda_view_to_cpu(grid)?;
            let (_, cpu_out) = run_grid_sample(
                cpu_pool(),
                rebind_view(input, &h_in),
                rebind_view(grid, &h_gr),
                gs_mode,
                gs_pad,
                align_corners,
            )?;
            out.write_from_host_bytes(cpu_out.as_slice())?;
        }
        Ok(out)
    }

    /// 18. 4D/5D `grid_sample` backward returning `(grad_input, grad_grid)`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_wave12_grid_sample_bwd(
        &self,
        grad_out: TensorView<'_>,
        input: TensorView<'_>,
        grid: TensorView<'_>,
        mode: u32,
        padding_mode: u32,
        align_corners: bool,
    ) -> FireResult<(CudaBuffer, CudaBuffer)> {
        const OP: &str = "run_wave12_grid_sample_bwd";
        let gs_mode = decode_grid_sample_mode(mode, OP)?;
        let gs_pad = decode_grid_sample_padding(padding_mode, OP)?;
        let _out_shape = validate_grid_sample_backward(
            &grad_out,
            &input,
            &grid,
            gs_mode,
            gs_pad,
            align_corners,
        )?;
        let mut dtype_code = cuda_float_dtype_code(input.dtype)?;

        let (go_buf, go_off_sz) = self.ensure_contiguous_cuda(grad_out, OP, "grad_out")?;
        let (in_buf, in_off_sz) = self.ensure_contiguous_cuda(input, OP, "input")?;
        let (gr_buf, gr_off_sz) = self.ensure_contiguous_cuda(grid, OP, "grid")?;

        let in_numel = input.shape.checked_numel()?;
        let gr_numel = grid.shape.checked_numel()?;
        let elem_bytes = input.dtype.byte_size();
        let grad_in_f32 =
            self.pool
                .alloc_zeroed(checked_elem_bytes(in_numel, 4, OP, "grad_in_f32")?)?;
        let mut grad_grid =
            self.pool
                .alloc_zeroed(checked_elem_bytes(gr_numel, elem_bytes, OP, "grad_grid")?)?;

        let is_5d_bool = input.shape.rank() == 5;
        let in_d = input.shape.dims();
        let gr_d = grid.shape.dims();
        let (n, c, d_in, h_in, w_in, d_out, h_out, w_out) = if is_5d_bool {
            (
                in_d[0], in_d[1], in_d[2], in_d[3], in_d[4], gr_d[1], gr_d[2], gr_d[3],
            )
        } else {
            (in_d[0], in_d[1], 1, in_d[2], in_d[3], 1, gr_d[1], gr_d[2])
        };

        let spatial_work = n
            .checked_mul(d_out)
            .and_then(|v| v.checked_mul(h_out))
            .and_then(|v| v.checked_mul(w_out))
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: spatial work overflow")))?;

        if spatial_work > 0 && grad_out.shape.checked_numel()? > 0 {
            let launch_grid = grid_1d(spatial_work, OP)?;
            let mut go_ptr = go_buf.device_ptr();
            let mut in_ptr = in_buf.device_ptr();
            let mut gr_ptr = gr_buf.device_ptr();
            let mut gi_ptr = grad_in_f32.device_ptr();
            let mut gg_ptr = grad_grid.device_ptr();
            let mut go_off = checked_u64(go_off_sz, OP, "go_off")?;
            let mut in_off = checked_u64(in_off_sz, OP, "inp_off")?;
            let mut gr_off = checked_u64(gr_off_sz, OP, "grid_off")?;
            let mut n_u32 = checked_u32(n, OP, "N")?;
            let mut c_u32 = checked_u32(c, OP, "C")?;
            let mut di_u32 = checked_u32(d_in, OP, "D_in")?;
            let mut hi_u32 = checked_u32(h_in, OP, "H_in")?;
            let mut wi_u32 = checked_u32(w_in, OP, "W_in")?;
            let mut do_u32 = checked_u32(d_out, OP, "D_out")?;
            let mut ho_u32 = checked_u32(h_out, OP, "H_out")?;
            let mut wo_u32 = checked_u32(w_out, OP, "W_out")?;
            let mut mode_u32 = mode;
            let mut pad_u32 = padding_mode;
            let mut ac_i32 = i32::from(align_corners);
            let mut is_5d_i32 = i32::from(is_5d_bool);

            let mut args = [
                arg_ptr(&mut go_ptr),
                arg_ptr(&mut in_ptr),
                arg_ptr(&mut gr_ptr),
                arg_ptr(&mut gi_ptr),
                arg_ptr(&mut gg_ptr),
                arg_ptr(&mut go_off),
                arg_ptr(&mut in_off),
                arg_ptr(&mut gr_off),
                arg_ptr(&mut n_u32),
                arg_ptr(&mut c_u32),
                arg_ptr(&mut di_u32),
                arg_ptr(&mut hi_u32),
                arg_ptr(&mut wi_u32),
                arg_ptr(&mut do_u32),
                arg_ptr(&mut ho_u32),
                arg_ptr(&mut wo_u32),
                arg_ptr(&mut mode_u32),
                arg_ptr(&mut pad_u32),
                arg_ptr(&mut ac_i32),
                arg_ptr(&mut is_5d_i32),
                arg_ptr(&mut dtype_code),
            ];
            // SAFETY: All buffers belong to `self.pool` with validated shapes and capacities;
            // `args` matches `fire_cuda_wave12_grid_sample_bwd` ABI exactly.
            unsafe {
                self.launch_cached_kernel(
                    "fire_cuda_wave12_grid_sample_bwd",
                    CUDA_WAVE12_GRID_SAMPLE_SRC,
                    &[],
                    launch_grid,
                    [BLOCK_1D, 1, 1],
                    0,
                    &mut args,
                )?;
            }
        }

        let mut grad_in = if input.dtype == DType::F32 {
            grad_in_f32
        } else {
            let grad_in_typed = self.pool.alloc_zeroed(checked_elem_bytes(
                in_numel,
                elem_bytes,
                OP,
                "grad_input",
            )?)?;
            if in_numel > 0 {
                let cast_grid = grid_1d(in_numel, OP)?;
                let mut src_ptr = grad_in_f32.device_ptr();
                let mut dst_ptr = grad_in_typed.device_ptr();
                let mut n_u64 = checked_u64(in_numel, OP, "in_numel")?;
                let mut cast_args = [
                    arg_ptr(&mut src_ptr),
                    arg_ptr(&mut dst_ptr),
                    arg_ptr(&mut n_u64),
                    arg_ptr(&mut dtype_code),
                ];
                // SAFETY: `grad_in_f32` and `grad_in_typed` belong to `self.pool` with `in_numel`
                // elements; `cast_args` matches `fire_cuda_wave12_cast_f32_to_dtype` ABI exactly.
                unsafe {
                    self.launch_cached_kernel(
                        "fire_cuda_wave12_cast_f32_to_dtype",
                        CUDA_WAVE12_GRID_SAMPLE_SRC,
                        &[],
                        cast_grid,
                        [BLOCK_1D, 1, 1],
                        0,
                        &mut cast_args,
                    )?;
                }
            }
            grad_in_typed
        };

        if is_mock_cuda(self) && spatial_work > 0 && grad_out.shape.checked_numel()? > 0 {
            let h_go = cuda_view_to_cpu(grad_out)?;
            let h_in = cuda_view_to_cpu(input)?;
            let h_gr = cuda_view_to_cpu(grid)?;
            let (gi_opt, gg_opt) = run_grid_sample_backward(
                cpu_pool(),
                rebind_view(grad_out, &h_go),
                rebind_view(input, &h_in),
                rebind_view(grid, &h_gr),
                gs_mode,
                gs_pad,
                align_corners,
                true,
                true,
            )?;
            if let Some(gi) = gi_opt {
                grad_in.write_from_host_bytes(gi.as_slice())?;
            }
            if let Some(gg) = gg_opt {
                grad_grid.write_from_host_bytes(gg.as_slice())?;
            }
        }
        Ok((grad_in, grad_grid))
    }

    /// 19. 4D/5D `affine_grid` forward generator.
    pub fn run_wave12_affine_grid(
        &self,
        theta: TensorView<'_>,
        size: &[usize],
        align_corners: bool,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "run_wave12_affine_grid";
        let out_shape = validate_affine_grid(&theta, size)?;
        let mut dtype_code = cuda_float_dtype_code(theta.dtype)?;
        let (th_buf, th_off_sz) = self.ensure_contiguous_cuda(theta, OP, "theta")?;

        let out_numel = out_shape.checked_numel()?;
        let out_bytes = checked_elem_bytes(out_numel, theta.dtype.byte_size(), OP, "out")?;
        let mut out = self.pool.alloc_uninit(out_bytes)?;

        let is_5d_bool = size.len() == 5;
        let (n, d, h, w) = if is_5d_bool {
            (size[0], size[2], size[3], size[4])
        } else {
            (size[0], 1, size[2], size[3])
        };
        let total_pts = n
            .checked_mul(d)
            .and_then(|v| v.checked_mul(h))
            .and_then(|v| v.checked_mul(w))
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: total_pts overflow")))?;
        if total_pts == 0 {
            return Ok(out);
        }

        let launch_grid = grid_1d(total_pts, OP)?;
        let mut th_ptr = th_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut th_off = checked_u64(th_off_sz, OP, "th_off")?;
        let mut n_u32 = checked_u32(n, OP, "N")?;
        let mut d_u32 = checked_u32(d, OP, "D")?;
        let mut h_u32 = checked_u32(h, OP, "H")?;
        let mut w_u32 = checked_u32(w, OP, "W")?;
        let mut ac_i32 = i32::from(align_corners);
        let mut is_5d_i32 = i32::from(is_5d_bool);

        let mut args = [
            arg_ptr(&mut th_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut th_off),
            arg_ptr(&mut n_u32),
            arg_ptr(&mut d_u32),
            arg_ptr(&mut h_u32),
            arg_ptr(&mut w_u32),
            arg_ptr(&mut ac_i32),
            arg_ptr(&mut is_5d_i32),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: All buffers belong to `self.pool` with validated shapes and capacities; `args`
        // matches `fire_cuda_wave12_affine_grid` ABI exactly.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_wave12_affine_grid",
                CUDA_WAVE12_GRID_SAMPLE_SRC,
                &[],
                launch_grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        if is_mock_cuda(self) {
            let h_th = cuda_view_to_cpu(theta)?;
            let (_, cpu_out) =
                run_affine_grid(cpu_pool(), rebind_view(theta, &h_th), size, align_corners)?;
            out.write_from_host_bytes(cpu_out.as_slice())?;
        }
        Ok(out)
    }

    /// 20. 1D forward/inverse DFT along `dim` producing interleaved `Complex64` `(re, im)` pairs.
    pub fn run_wave12_fft1d(
        &self,
        x: TensorView<'_>,
        dim: usize,
        inverse: bool,
        norm_scale: f64,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "run_wave12_fft1d";
        let (mut input_is_real, mut dtype_code) = match x.dtype {
            DType::Complex64 => (0i32, 0i32),
            other => (1i32, cuda_float_dtype_code(other)?),
        };
        let (outer, axis_len, inner) = axis_layout(x.shape, dim, OP)?;
        let (x_buf, x_off_sz) = self.ensure_contiguous_cuda(x, OP, "x")?;
        let total = x.shape.checked_numel()?;
        let out_bytes = checked_elem_bytes(total, DType::Complex64.byte_size(), OP, "out")?;
        let mut out = self.pool.alloc_uninit(out_bytes)?;
        if total == 0 {
            return Ok(out);
        }

        let grid = grid_1d(total, OP)?;
        let mut x_ptr = x_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut x_off = checked_u64(x_off_sz, OP, "x_off")?;
        let mut outer_u64 = checked_u64(outer, OP, "outer")?;
        let mut axis_u64 = checked_u64(axis_len, OP, "axis_len")?;
        let mut inner_u64 = checked_u64(inner, OP, "inner")?;
        let mut inv_i32 = i32::from(inverse);
        let mut scale_f32 = norm_scale as f32;
        let mut args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut outer_u64),
            arg_ptr(&mut axis_u64),
            arg_ptr(&mut inner_u64),
            arg_ptr(&mut inv_i32),
            arg_ptr(&mut scale_f32),
            arg_ptr(&mut input_is_real),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: All buffers belong to `self.pool` with checked capacities and `args` matches
        // `fire_cuda_wave12_fft1d` ABI exactly.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_wave12_fft1d",
                CUDA_WAVE12_FFT_SPMM_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        if is_mock_cuda(self) {
            mock_fft1d(
                x_buf.as_buf(),
                x_off_sz,
                (outer, axis_len, inner),
                x.dtype,
                inverse,
                norm_scale,
                &mut out,
            )?;
        }
        Ok(out)
    }

    /// 21. CSR Sparse Matrix-Matrix Multiplication `Y [m, n] = A_csr [m, k] @ rhs [k, n]`.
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
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "run_wave12_csr_spmm";
        if values.dtype != rhs.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: values dtype {} does not match rhs dtype {}",
                values.dtype, rhs.dtype
            )));
        }
        let mut dtype_code = cuda_float_dtype_code(values.dtype)?;
        let mut crow_is_i64 = index_is_i64(crow_indices.dtype, OP, "crow_indices")?;
        let mut col_is_i64 = index_is_i64(col_indices.dtype, OP, "col_indices")?;

        let expected_crow = m
            .checked_add(1)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: m + 1 overflow")))?;
        if crow_indices.shape.rank() != 1 || crow_indices.shape.dims()[0] != expected_crow {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: expected 1-D crow_indices of len {expected_crow}, got {}",
                crow_indices.shape
            )));
        }
        if col_indices.shape.rank() != 1 || values.shape.rank() != 1 {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: col_indices ({}) and values ({}) must be 1-D",
                col_indices.shape, values.shape
            )));
        }
        let nnz = values.shape.dims()[0];
        if col_indices.shape.dims()[0] != nnz {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: col_indices len ({}) does not match values len ({nnz})",
                col_indices.shape.dims()[0]
            )));
        }
        if rhs.shape.dims() != [k, n] {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: expected rhs shape [{k}, {n}], got {}",
                rhs.shape
            )));
        }

        let (crow_buf, crow_off_sz) = self.ensure_contiguous_cuda(crow_indices, OP, "crow")?;
        let (col_buf, col_off_sz) = self.ensure_contiguous_cuda(col_indices, OP, "col")?;
        let (val_buf, val_off_sz) = self.ensure_contiguous_cuda(values, OP, "values")?;
        let (rhs_buf, rhs_off_sz) = self.ensure_contiguous_cuda(rhs, OP, "rhs")?;

        let out_numel = m
            .checked_mul(n)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: m * n overflow")))?;
        let out_bytes = checked_elem_bytes(out_numel, values.dtype.byte_size(), OP, "out")?;
        if out_numel == 0 || k == 0 || nnz == 0 {
            validate_host_csr_indices(
                crow_buf.as_buf(),
                crow_off_sz,
                crow_indices.dtype,
                col_buf.as_buf(),
                col_off_sz,
                col_indices.dtype,
                m,
                k,
                nnz,
                OP,
            )?;
            return self.pool.alloc_zeroed(out_bytes);
        }

        let mut out = self.pool.alloc_uninit(out_bytes)?;
        let err_flag = self.pool.alloc_zeroed(4)?;
        let grid = grid_1d(out_numel, OP)?;
        let mut crow_ptr = crow_buf.device_ptr();
        let mut col_ptr = col_buf.device_ptr();
        let mut val_ptr = val_buf.device_ptr();
        let mut rhs_ptr = rhs_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut err_ptr = err_flag.device_ptr();
        let mut crow_off = checked_u64(crow_off_sz, OP, "crow_off")?;
        let mut col_off = checked_u64(col_off_sz, OP, "col_off")?;
        let mut val_off = checked_u64(val_off_sz, OP, "val_off")?;
        let mut rhs_off = checked_u64(rhs_off_sz, OP, "rhs_off")?;
        let mut m_u64 = checked_u64(m, OP, "m")?;
        let mut k_u64 = checked_u64(k, OP, "k")?;
        let mut n_u64 = checked_u64(n, OP, "n")?;
        let mut nnz_u64 = checked_u64(nnz, OP, "nnz")?;
        let mut args = [
            arg_ptr(&mut crow_ptr),
            arg_ptr(&mut col_ptr),
            arg_ptr(&mut val_ptr),
            arg_ptr(&mut rhs_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut err_ptr),
            arg_ptr(&mut crow_off),
            arg_ptr(&mut col_off),
            arg_ptr(&mut val_off),
            arg_ptr(&mut rhs_off),
            arg_ptr(&mut m_u64),
            arg_ptr(&mut k_u64),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut nnz_u64),
            arg_ptr(&mut crow_is_i64),
            arg_ptr(&mut col_is_i64),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: All buffers belong to `self.pool` with validated shapes and capacities; `err_flag`
        // is a 4-byte zeroed device word; `args` matches `fire_cuda_wave12_csr_spmm` ABI exactly.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_wave12_csr_spmm",
                CUDA_WAVE12_FFT_SPMM_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        if !is_mock_cuda(self) {
            let raw = err_flag.read_to_host_bytes()?;
            if raw.len() >= 4 {
                let flags = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
                if (flags & 1u32) != 0 {
                    return Err(FireError::InvalidArgument(format!(
                        "{OP}: invalid CSR crow_indices (must satisfy crow[0] == 0, non-decreasing, and crow[{m}] == {nnz})"
                    )));
                }
                if (flags & 2u32) != 0 {
                    return Err(FireError::OutOfBounds(format!(
                        "{OP}: CSR col_indices contains index out of bounds for K={k}"
                    )));
                }
            }
        } else {
            validate_host_csr_indices(
                crow_buf.as_buf(),
                crow_off_sz,
                crow_indices.dtype,
                col_buf.as_buf(),
                col_off_sz,
                col_indices.dtype,
                m,
                k,
                nnz,
                OP,
            )?;
            let h_crow = cuda_view_to_cpu(crow_indices)?;
            let h_col = cuda_view_to_cpu(col_indices)?;
            let h_val = cuda_view_to_cpu(values)?;
            let h_rhs = cuda_view_to_cpu(rhs)?;
            let cpu_out = cpu_csr_spmm(
                cpu_pool(),
                rebind_view(crow_indices, &h_crow),
                rebind_view(col_indices, &h_col),
                rebind_view(values, &h_val),
                rebind_view(rhs, &h_rhs),
                m,
                k,
                n,
            )?;
            out.write_from_host_bytes(cpu_out.as_slice())?;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda::ops_dispatch::{mock_cuda_launch_count, new_mock_cuda_context};

    fn make_cuda_storage(
        ctx: &crate::cuda::CudaContext,
        shape: &Shape,
        dtype: DType,
    ) -> StorageBuffer {
        let bytes = shape.numel() * dtype.byte_size();
        StorageBuffer::Cuda(ctx.alloc_zeroed(bytes).expect("alloc cuda storage"))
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
    fn all_21_wave12_cuda_dispatch_methods_compile_and_launch_on_mock_context() {
        let ctx = new_mock_cuda_context(0).expect("mock cuda ctx");
        let before_launches = mock_cuda_launch_count();

        let s_2x4 = Shape::new(&[2, 4]);
        let st_2x4 = Strides::contiguous(&s_2x4);
        let s_2 = Shape::new(&[2]);
        let st_2 = Strides::contiguous(&s_2);

        let x_2x4 = make_cuda_storage(&ctx, &s_2x4, DType::F32);
        let y_2x4 = make_cuda_storage(&ctx, &s_2x4, DType::F32);
        let z_2x4 = make_cuda_storage(&ctx, &s_2x4, DType::F32);
        let red_2 = make_cuda_storage(&ctx, &s_2, DType::F32);
        let idx_2x4 = make_cuda_storage(&ctx, &s_2x4, DType::I32);

        // 1 & 2. logsumexp fwd & bwd
        let lse = ctx
            .run_wave12_logsumexp_fwd(view(&x_2x4, &s_2x4, &st_2x4, DType::F32), 1, false)
            .expect("logsumexp_fwd");
        assert_eq!(lse.len(), 2 * 4);
        let lse_gx = ctx
            .run_wave12_logsumexp_bwd(
                view(&red_2, &s_2, &st_2, DType::F32),
                view(&x_2x4, &s_2x4, &st_2x4, DType::F32),
                view(&red_2, &s_2, &st_2, DType::F32),
                1,
            )
            .expect("logsumexp_bwd");
        assert_eq!(lse_gx.len(), 8 * 4);

        // 3 & 4. amax/amin fwd & bwd
        let amax = ctx
            .run_wave12_amax_amin_fwd(view(&x_2x4, &s_2x4, &st_2x4, DType::F32), 1, false, true)
            .expect("amax_fwd");
        assert_eq!(amax.len(), 2 * 4);
        let amax_gx = ctx
            .run_wave12_amax_amin_bwd(
                view(&red_2, &s_2, &st_2, DType::F32),
                view(&x_2x4, &s_2x4, &st_2x4, DType::F32),
                view(&red_2, &s_2, &st_2, DType::F32),
                1,
            )
            .expect("amax_bwd");
        assert_eq!(amax_gx.len(), 8 * 4);

        // 5. nan_reduce
        let nanmean = ctx
            .run_wave12_nan_reduce(view(&x_2x4, &s_2x4, &st_2x4, DType::F32), 1, true)
            .expect("nan_reduce");
        assert_eq!(nanmean.len(), 2 * 4);

        // 6 & 7. prod fwd & bwd
        let prod = ctx
            .run_wave12_prod_fwd(view(&x_2x4, &s_2x4, &st_2x4, DType::F32), 1, false)
            .expect("prod_fwd");
        assert_eq!(prod.len(), 2 * 4);
        let prod_gx = ctx
            .run_wave12_prod_bwd(
                view(&red_2, &s_2, &st_2, DType::F32),
                view(&x_2x4, &s_2x4, &st_2x4, DType::F32),
                1,
            )
            .expect("prod_bwd");
        assert_eq!(prod_gx.len(), 8 * 4);

        // 8. addcmul / addcdiv
        let acm = ctx
            .run_wave12_addcmul_addcdiv(
                view(&x_2x4, &s_2x4, &st_2x4, DType::F32),
                view(&y_2x4, &s_2x4, &st_2x4, DType::F32),
                view(&z_2x4, &s_2x4, &st_2x4, DType::F32),
                0.5,
                false,
            )
            .expect("addcmul");
        assert_eq!(acm.len(), 8 * 4);

        // 9. predicates (isnan -> Bool, nan_to_num -> F32)
        let pred_bool = ctx
            .run_wave12_predicates(view(&x_2x4, &s_2x4, &st_2x4, DType::F32), 0, 0.0, 1.0, -1.0)
            .expect("pred_isnan");
        assert_eq!(pred_bool.len(), 8);
        let pred_ntn = ctx
            .run_wave12_predicates(view(&x_2x4, &s_2x4, &st_2x4, DType::F32), 5, 0.0, 1e9, -1e9)
            .expect("pred_nan_to_num");
        assert_eq!(pred_ntn.len(), 8 * 4);

        // 10 & 11. scatter_reduce fwd & bwd
        let sr = ctx
            .run_wave12_scatter_reduce_fwd(
                view(&x_2x4, &s_2x4, &st_2x4, DType::F32),
                1,
                view(&idx_2x4, &s_2x4, &st_2x4, DType::I32),
                view(&y_2x4, &s_2x4, &st_2x4, DType::F32),
                0,
                true,
            )
            .expect("scatter_reduce_fwd");
        assert_eq!(sr.len(), 8 * 4);
        let (sr_gd, sr_gs) = ctx
            .run_wave12_scatter_reduce_bwd(
                view(&z_2x4, &s_2x4, &st_2x4, DType::F32),
                view(&y_2x4, &s_2x4, &st_2x4, DType::F32),
                view(&x_2x4, &s_2x4, &st_2x4, DType::F32),
                1,
                view(&idx_2x4, &s_2x4, &st_2x4, DType::I32),
                view(&y_2x4, &s_2x4, &st_2x4, DType::F32),
                2,
                true,
            )
            .expect("scatter_reduce_bwd");
        assert_eq!(sr_gd.len(), 8 * 4);
        assert_eq!(sr_gs.len(), 8 * 4);

        // 12 & 13. segment_reduce fwd & bwd
        let s_seg_len = Shape::new(&[1]);
        let st_seg_len = Strides::contiguous(&s_seg_len);
        let seg_lens = StorageBuffer::Cuda(
            ctx.alloc_from_bytes(&2i32.to_le_bytes())
                .expect("alloc seg_lens"),
        );
        let s_1x4 = Shape::new(&[1, 4]);
        let st_1x4 = Strides::contiguous(&s_1x4);
        let seg_out_s = make_cuda_storage(&ctx, &s_1x4, DType::F32);
        let seg_f = ctx
            .run_wave12_segment_reduce_fwd(
                view(&x_2x4, &s_2x4, &st_2x4, DType::F32),
                view(&seg_lens, &s_seg_len, &st_seg_len, DType::I32),
                0,
                None,
            )
            .expect("segment_reduce_fwd");
        assert_eq!(seg_f.len(), 4 * 4);
        let seg_b = ctx
            .run_wave12_segment_reduce_bwd(
                view(&seg_out_s, &s_1x4, &st_1x4, DType::F32),
                view(&seg_out_s, &s_1x4, &st_1x4, DType::F32),
                view(&x_2x4, &s_2x4, &st_2x4, DType::F32),
                view(&seg_lens, &s_seg_len, &st_seg_len, DType::I32),
                1,
            )
            .expect("segment_reduce_bwd");
        assert_eq!(seg_b.len(), 8 * 4);

        // 14. order_stats
        let (os_v, os_i) = ctx
            .run_wave12_order_stats(view(&x_2x4, &s_2x4, &st_2x4, DType::F32), 1, 0, 0.0)
            .expect("order_stats");
        assert_eq!(os_v.len(), 2 * 4);
        assert_eq!(os_i.len(), 2 * 8);

        // 15. conv3d_fwd
        let s_c3_in = Shape::new(&[1, 2, 3, 3, 3]);
        let st_c3_in = Strides::contiguous(&s_c3_in);
        let s_c3_w = Shape::new(&[2, 2, 2, 2, 2]);
        let st_c3_w = Strides::contiguous(&s_c3_w);
        let c3_in = make_cuda_storage(&ctx, &s_c3_in, DType::F32);
        let c3_w = make_cuda_storage(&ctx, &s_c3_w, DType::F32);
        let c3_out = ctx
            .run_wave12_conv3d_fwd(
                view(&c3_in, &s_c3_in, &st_c3_in, DType::F32),
                view(&c3_w, &s_c3_w, &st_c3_w, DType::F32),
                Some(view(&red_2, &s_2, &st_2, DType::F32)),
                [1, 1, 1],
                [0, 0, 0],
                [1, 1, 1],
                1,
            )
            .expect("conv3d_fwd");
        assert_eq!(c3_out.len(), 2 * 2 * 2 * 2 * 4);

        // 16. conv_transpose2d_fwd
        let s_ct_in = Shape::new(&[1, 2, 3, 3]);
        let st_ct_in = Strides::contiguous(&s_ct_in);
        let s_ct_w = Shape::new(&[2, 2, 2, 2]);
        let st_ct_w = Strides::contiguous(&s_ct_w);
        let ct_in = make_cuda_storage(&ctx, &s_ct_in, DType::F32);
        let ct_w = make_cuda_storage(&ctx, &s_ct_w, DType::F32);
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
            .expect("conv_transpose2d_fwd");
        assert_eq!(ct_out.len(), 2 * 4 * 4 * 4);

        // 17, 18, 19. grid_sample fwd & bwd + affine_grid
        let s_gs_grid = Shape::new(&[1, 2, 2, 2]);
        let st_gs_grid = Strides::contiguous(&s_gs_grid);
        let gs_grid = make_cuda_storage(&ctx, &s_gs_grid, DType::F32);
        let gs_fwd = ctx
            .run_wave12_grid_sample_fwd(
                view(&ct_in, &s_ct_in, &st_ct_in, DType::F32),
                view(&gs_grid, &s_gs_grid, &st_gs_grid, DType::F32),
                0,
                0,
                false,
            )
            .expect("grid_sample_fwd");
        assert_eq!(gs_fwd.len(), 2 * 2 * 2 * 4);

        let s_gs_go = Shape::new(&[1, 2, 2, 2]);
        let st_gs_go = Strides::contiguous(&s_gs_go);
        let gs_go = make_cuda_storage(&ctx, &s_gs_go, DType::F32);
        let (gs_gi, gs_gg) = ctx
            .run_wave12_grid_sample_bwd(
                view(&gs_go, &s_gs_go, &st_gs_go, DType::F32),
                view(&ct_in, &s_ct_in, &st_ct_in, DType::F32),
                view(&gs_grid, &s_gs_grid, &st_gs_grid, DType::F32),
                0,
                1,
                true,
            )
            .expect("grid_sample_bwd");
        assert_eq!(gs_gi.len(), 2 * 3 * 3 * 4);
        assert_eq!(gs_gg.len(), 2 * 2 * 2 * 4);

        let s_theta = Shape::new(&[1, 2, 3]);
        let st_theta = Strides::contiguous(&s_theta);
        let theta = make_cuda_storage(&ctx, &s_theta, DType::F32);
        let ag_out = ctx
            .run_wave12_affine_grid(
                view(&theta, &s_theta, &st_theta, DType::F32),
                &[1, 2, 3, 4],
                false,
            )
            .expect("affine_grid");
        assert_eq!(ag_out.len(), 3 * 4 * 2 * 4);

        // 20. fft1d
        let c64_in = make_cuda_storage(&ctx, &s_2x4, DType::Complex64);
        let fft_out = ctx
            .run_wave12_fft1d(
                view(&c64_in, &s_2x4, &st_2x4, DType::Complex64),
                1,
                false,
                1.0,
            )
            .expect("fft1d");
        assert_eq!(fft_out.len(), 8 * 8);

        // 21. csr_spmm
        let s_crow = Shape::new(&[3]);
        let st_crow = Strides::contiguous(&s_crow);
        let s_nnz = Shape::new(&[2]);
        let st_nnz = Strides::contiguous(&s_nnz);
        let s_rhs = Shape::new(&[4, 3]);
        let st_rhs = Strides::contiguous(&s_rhs);
        let crow_bytes: Vec<u8> = [0i32, 1, 2].iter().flat_map(|v| v.to_le_bytes()).collect();
        let crow = StorageBuffer::Cuda(ctx.alloc_from_bytes(&crow_bytes).expect("alloc crow"));
        let col = make_cuda_storage(&ctx, &s_nnz, DType::I32);
        let vals = make_cuda_storage(&ctx, &s_nnz, DType::F32);
        let rhs = make_cuda_storage(&ctx, &s_rhs, DType::F32);
        let spmm_out = ctx
            .run_wave12_csr_spmm(
                view(&crow, &s_crow, &st_crow, DType::I32),
                view(&col, &s_nnz, &st_nnz, DType::I32),
                view(&vals, &s_nnz, &st_nnz, DType::F32),
                view(&rhs, &s_rhs, &st_rhs, DType::F32),
                2,
                4,
                3,
            )
            .expect("csr_spmm");
        assert_eq!(spmm_out.len(), 2 * 3 * 4);

        let after_launches = mock_cuda_launch_count();
        assert!(
            after_launches >= before_launches + 22,
            "expected at least 22 kernel launches across all 21 Wave 12 methods, got {}",
            after_launches - before_launches
        );
    }

    #[test]
    fn wave13_cuda_wave12_extended_int_dtypes_execute_natively() {
        let ctx = new_mock_cuda_context(0).expect("mock cuda ctx");
        let s = Shape::new(&[2, 3]);
        let st = Strides::contiguous(&s);

        let i16_bytes: Vec<u8> = [-4i16, 2, 7, -1, 5, 3]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let u16_bytes: Vec<u8> = [2u16, 4, 6, 1, 3, 5]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let u32_bytes: Vec<u8> = [2u32, 3, 5, 10, 20, 30]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let u64_bytes: Vec<u8> = [3u64, 5, 7, 2, 4, 6]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();

        for (dt, raw) in [
            (DType::I16, i16_bytes),
            (DType::U16, u16_bytes),
            (DType::U32, u32_bytes),
            (DType::U64, u64_bytes),
        ] {
            let buf = StorageBuffer::Cuda(ctx.alloc_from_bytes(&raw).expect("alloc"));
            let v = view(&buf, &s, &st, dt);

            let isfinite = ctx
                .run_wave12_predicates(v, 2, 0.0, 0.0, 0.0)
                .expect("isfinite");
            assert_eq!(isfinite.read_to_host_bytes().expect("d2h"), vec![1u8; 6]);

            let isnan = ctx
                .run_wave12_predicates(v, 0, 0.0, 0.0, 0.0)
                .expect("isnan");
            assert_eq!(isnan.read_to_host_bytes().expect("d2h"), vec![0u8; 6]);

            let ntn = ctx
                .run_wave12_predicates(v, 5, 0.0, 1.0, -1.0)
                .expect("nan_to_num");
            assert_eq!(ntn.read_to_host_bytes().expect("d2h"), raw);

            let amax = ctx
                .run_wave12_amax_amin_fwd(v, 1, false, true)
                .expect("amax");
            assert_eq!(amax.len(), 2 * dt.byte_size());

            let amin = ctx
                .run_wave12_amax_amin_fwd(v, 1, false, false)
                .expect("amin");
            assert_eq!(amin.len(), 2 * dt.byte_size());

            let nansum = ctx.run_wave12_nan_reduce(v, 1, false).expect("nansum");
            assert_eq!(nansum.len(), 2 * dt.byte_size());

            let prod = ctx.run_wave12_prod_fwd(v, 1, false).expect("prod");
            assert_eq!(prod.len(), 2 * dt.byte_size());
        }
    }
}
