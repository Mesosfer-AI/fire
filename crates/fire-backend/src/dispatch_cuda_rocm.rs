//! Wave 11 Group 25 end-to-end `Device::Cuda` and `Device::Rocm` backend dispatch helpers.
//!
//! Routes dense supported-dtype operations directly to native `CudaContext` / `RocmContext`
//! kernels (`cublas_sgemm_row_major` / `hipblas_sgemm_row_major` and compiled PTX / HSACO
//! kernels), and routes strided, broadcasted, `F64`/`FP8`, or uncovered operations cleanly
//! through explicit host fallbacks that always validate discrete GPU context availability
//! first and account for every host transfer via `record_fallback_op()`.

use fire_alloc::PooledCpuBuffer;
use fire_types::{DType, Device, FireError, FireResult, Shape, Strides};

use crate::cuda::kernels_wave10::{
    CudaBitwiseOp, CudaReduceOp, CudaSpecialBinaryOp, CudaSpecialUnaryOp,
};
use crate::cuda::pool::CudaBuffer;
use crate::cuda::{CublasGemmParams, CudaContext};
use crate::dispatch_comp_special::{SpecialBinaryOp, SpecialUnaryOp};
use crate::dispatch_comp_tensor::{CompFloatBinaryOp, CompIntBinaryOp};
use crate::dispatch_cuda_rocm_wave13;
use crate::dispatch_wave14::FlexScoreModKind;
use crate::rocm::ops_dispatch::{
    rocm_dispatch_context, RocmBitwiseOp, RocmSpecialBinaryOp, RocmSpecialUnaryOp,
};
use crate::rocm::pool::RocmBuffer;
use crate::{
    cpu, cpu_pool, cuda, host_copy_buffer, rebind_view, record_cuda_op, record_fallback_op,
    record_rocm_op, unsupported_device_err, BinaryOp, CrossEntropyOpts, FusedStep, ReduceOp,
    StorageBuffer, TensorView, UnaryOp,
};

// ============================================================================
// Discrete GPU Readiness, Buffer Extraction, & Reusable Host-Fallback Helpers
// ============================================================================

/// Returns `true` for floating-point dtypes supported natively by CUDA PTX and ROCm HIP kernels.
#[inline]
pub(crate) fn is_discrete_gpu_native_float(dtype: DType) -> bool {
    matches!(dtype, DType::F32 | DType::F16 | DType::BF16)
}

/// Returns `true` for floating-point and FP8 dtypes supported natively by Wave 12 CUDA/ROCm kernels.
#[inline]
pub(crate) fn is_discrete_gpu_wave12_float(dtype: DType) -> bool {
    matches!(
        dtype,
        DType::F32 | DType::F16 | DType::BF16 | DType::F8E4M3Fn | DType::F8E5M2
    )
}

/// Returns `true` for real floating-point, FP8, integer, and boolean dtypes supported natively
/// by Wave 12 CUDA/ROCm scalar kernels.
#[inline]
pub(crate) fn is_discrete_gpu_wave12_scalar(dtype: DType) -> bool {
    is_discrete_gpu_wave12_float(dtype)
        || matches!(
            dtype,
            DType::I32 | DType::I64 | DType::I8 | DType::U8 | DType::Bool
        )
}

/// Returns `true` for all 8 signed/unsigned integer dtypes supported natively by Wave 13
/// CUDA/ROCm 17-dtype kernels (`I8`, `U8`, `I16`, `U16`, `I32`, `U32`, `I64`, `U64`).
#[inline]
pub(crate) fn is_discrete_gpu_wave13_int(dtype: DType) -> bool {
    dtype.is_integer()
}

/// Validates that a live or test-injected CUDA/ROCm context is available for `device`.
///
/// Must be called BEFORE executing any CPU fallback or incrementing `CPU_FALLBACK_OPS`,
/// guaranteeing unavailable discrete GPU hosts return `Err(FireError::BackendUnavailable(_))`
/// without triggering hidden CPU execution or mutating fallback counters.
pub(crate) fn ensure_discrete_gpu_ready(device: Device) -> FireResult<()> {
    match device {
        Device::Cuda(ord) => {
            let _ = cuda::cuda_context_for_ordinal(ord)?;
            Ok(())
        }
        Device::Rocm(ord) => {
            let _ = rocm_dispatch_context(ord)?;
            Ok(())
        }
        other => Err(unsupported_device_err(other)),
    }
}

/// Uploads raw host bytes into a newly allocated buffer on `Device::Cuda(ord)` or `Device::Rocm(ord)`.
pub(crate) fn upload_to_discrete_gpu(device: Device, bytes: &[u8]) -> FireResult<StorageBuffer> {
    match device {
        Device::Cuda(ord) => {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            Ok(StorageBuffer::Cuda(ctx.alloc_from_bytes(bytes)?))
        }
        Device::Rocm(ord) => {
            let ctx = rocm_dispatch_context(ord)?;
            Ok(StorageBuffer::Rocm(ctx.alloc_from_bytes(bytes)?))
        }
        other => Err(unsupported_device_err(other)),
    }
}

#[inline]
fn as_cuda_buf<'a>(buf: &'a StorageBuffer, op: &str) -> FireResult<&'a CudaBuffer> {
    match buf {
        StorageBuffer::Cuda(b) => Ok(b),
        other => Err(FireError::DeviceMismatch(format!(
            "{op}: expected Device::Cuda storage, got {}",
            other.device()
        ))),
    }
}

#[inline]
fn as_rocm_buf<'a>(buf: &'a StorageBuffer, op: &str) -> FireResult<&'a RocmBuffer> {
    match buf {
        StorageBuffer::Rocm(b) => Ok(b),
        other => Err(FireError::DeviceMismatch(format!(
            "{op}: expected Device::Rocm storage, got {}",
            other.device()
        ))),
    }
}

#[inline]
fn checked_byte_len(elems: usize, dtype: DType, op: &str) -> FireResult<usize> {
    elems
        .checked_mul(dtype.byte_size())
        .ok_or_else(|| FireError::InvalidArgument(format!("{op}: byte size overflows usize")))
}

enum CudaBufView<'a> {
    Borrowed(&'a CudaBuffer),
    Owned(CudaBuffer),
}

impl CudaBufView<'_> {
    #[inline]
    fn as_buf(&self) -> &CudaBuffer {
        match self {
            Self::Borrowed(b) => b,
            Self::Owned(b) => b,
        }
    }
}

fn materialize_cuda_if_needed<'a>(
    ctx: &CudaContext,
    view: TensorView<'a>,
    op: &str,
) -> FireResult<(CudaBufView<'a>, usize)> {
    let buf = as_cuda_buf(view.buf, op)?;
    if view.is_contiguous() {
        Ok((CudaBufView::Borrowed(buf), view.offset))
    } else {
        Ok((CudaBufView::Owned(ctx.run_contiguous_copy(view)?), 0))
    }
}

fn materialize_cuda_expanded<'a>(
    ctx: &CudaContext,
    view: TensorView<'a>,
    target_shape: &Shape,
    target_strides: &Strides,
    op: &str,
) -> FireResult<(CudaBufView<'a>, usize)> {
    let buf = as_cuda_buf(view.buf, op)?;
    if view.shape == target_shape && view.is_contiguous() {
        return Ok((CudaBufView::Borrowed(buf), view.offset));
    }
    let expanded = TensorView {
        buf: view.buf,
        shape: target_shape,
        strides: target_strides,
        offset: view.offset,
        dtype: view.dtype,
    };
    Ok((CudaBufView::Owned(ctx.run_contiguous_copy(expanded)?), 0))
}

/// Classifies a 2D matrix slice `(rows, cols)` with non-negative strides `(s_row, s_col)` for
/// zero-copy row-major cuBLAS GEMM, returning `Some((trans, ld))` or `None` if materialization is
/// required.
#[inline]
fn classify_2d_gemm_layout(
    rows: usize,
    cols: usize,
    s_row: usize,
    s_col: usize,
) -> Option<(bool, usize)> {
    if rows == 0 || cols == 0 {
        return Some((false, cols.max(1)));
    }
    // Row-major non-transposed: elem(r, c) = base + r * ld + c, requiring ld >= cols.
    if (cols <= 1 || s_col == 1) && (rows <= 1 || s_row >= cols) {
        let ld = if rows <= 1 { cols.max(1) } else { s_row.max(1) };
        return Some((false, ld));
    }
    // Transposed row-major: stored [cols, rows] with elem(r, c) = base + c * ld + r, ld >= rows.
    if (rows <= 1 || s_row == 1) && (cols <= 1 || s_col >= rows) {
        let ld = if cols <= 1 { rows.max(1) } else { s_col.max(1) };
        return Some((true, ld));
    }
    None
}

/// Returns `Some(uniform_batch_stride)` if `expanded_batch_strides` over `batch_dims` maps flat
/// batch index `bi` linearly to `bi * uniform_batch_stride`.
fn uniform_batch_stride(batch_dims: &[usize], expanded_batch_strides: &[usize]) -> Option<usize> {
    let mut base_stride: Option<usize> = None;
    let mut expected_next: Option<usize> = None;
    for (&d, &s) in batch_dims.iter().zip(expanded_batch_strides.iter()).rev() {
        if d <= 1 {
            continue;
        }
        if base_stride.is_none() {
            base_stride = Some(s);
            expected_next = s.checked_mul(d);
        } else {
            let exp = expected_next?;
            if s != exp {
                return None;
            }
            expected_next = s.checked_mul(d);
        }
    }
    Some(base_stride.unwrap_or(0))
}

fn cuda_scale_dense_f32(
    ctx: &CudaContext,
    buf: &CudaBuffer,
    numel: usize,
    dtype: DType,
    alpha: f32,
) -> FireResult<CudaBuffer> {
    let scalar_shape = Shape::new(&[1]);
    let scalar_strides = Strides::contiguous(&scalar_shape);
    let mut alpha_buf = ctx.alloc_zeroed(dtype.byte_size())?;
    ctx.run_fill_strided(
        &mut alpha_buf,
        &scalar_shape,
        &scalar_strides,
        0,
        dtype,
        f64::from(alpha),
    )?;
    let out_bytes = checked_byte_len(numel, dtype, "matmul_scale")?;
    let mut out = ctx.alloc_zeroed(out_bytes)?;
    ctx.launch_binary_broadcast(
        buf,
        &alpha_buf,
        &mut out,
        0,
        0,
        &[numel],
        &[1isize],
        &[0isize],
        BinaryOp::Mul,
        dtype,
    )?;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn cuda_matmul_nd_with_ctx(
    ctx: &CudaContext,
    a: TensorView<'_>,
    b: TensorView<'_>,
    alpha: f32,
) -> FireResult<(Shape, CudaBuffer)> {
    cuda_matmul_with_output(ctx, a, b, alpha, a.dtype)
}

/// CUDA half matrix product with no rounding of the result to half.
pub fn run_matmul_fp32_out(a: TensorView<'_>, b: TensorView<'_>) -> FireResult<(Shape, StorageBuffer)> {
    let Device::Cuda(ord) = a.device() else {
        return Err(FireError::DeviceMismatch("matmul_fp32_out requires CUDA".into()));
    };
    if a.device() != b.device() {
        return Err(FireError::DeviceMismatch("matmul_fp32_out requires one device".into()));
    }
    if a.dtype != DType::F16 || b.dtype != DType::F16 {
        return Err(FireError::DTypeMismatch("matmul_fp32_out requires two FP16 inputs".into()));
    }
    if a.shape.rank() != 2 || b.shape.rank() != 2 {
        return Err(FireError::ShapeMismatch("matmul_fp32_out requires two matrices".into()));
    }
    let ctx = cuda::cuda_context_for_ordinal(ord)?;
    if !ctx.has_cublas() {
        return Err(FireError::BackendUnavailable("matmul_fp32_out requires cuBLAS".into()));
    }
    let (shape, out) = cuda_matmul_with_output(&ctx, a, b, 1.0, DType::F32)?;
    record_cuda_op(ord);
    Ok((shape, StorageBuffer::Cuda(out)))
}

fn cuda_matmul_with_output(
    ctx: &CudaContext,
    a: TensorView<'_>,
    b: TensorView<'_>,
    alpha: f32,
    out_dtype: DType,
) -> FireResult<(Shape, CudaBuffer)> {
    const OP: &str = "matmul_nd";
    let out_shape = cpu::matmul::matmul_nd_output_shape(a.shape, b.shape)?;
    let a_buf = as_cuda_buf(a.buf, OP)?;
    let b_buf = as_cuda_buf(b.buf, OP)?;

    let a_was_1d = a.shape.rank() == 1;
    let b_was_1d = b.shape.rank() == 1;
    let a_dims = a.shape.dims();
    let b_dims = b.shape.dims();
    let (a_batch_dims, m, k) = if a_was_1d {
        (&[][..], 1usize, a_dims[0])
    } else {
        (
            &a_dims[..a_dims.len() - 2],
            a_dims[a_dims.len() - 2],
            a_dims[a_dims.len() - 1],
        )
    };
    let (b_batch_dims, n) = if b_was_1d {
        (&[][..], 1usize)
    } else {
        (&b_dims[..b_dims.len() - 2], b_dims[b_dims.len() - 1])
    };
    let batch_shape = Shape::broadcast(&Shape::new(a_batch_dims), &Shape::new(b_batch_dims))?;
    let batch_total = batch_shape.checked_numel()?;
    let out_numel = out_shape.checked_numel()?;
    let out_bytes = checked_byte_len(out_numel, out_dtype, OP)?;

    if out_numel == 0 || k == 0 {
        return Ok((out_shape, ctx.alloc_zeroed(out_bytes)?));
    }

    let a_s = a.strides.as_slice();
    let b_s = b.strides.as_slice();
    let (sa_r, sa_c) = if a_was_1d {
        (0usize, a_s[0])
    } else {
        (a_s[a_s.len() - 2], a_s[a_s.len() - 1])
    };
    let (sb_r, sb_c) = if b_was_1d {
        (b_s[0], 0usize)
    } else {
        (b_s[b_s.len() - 2], b_s[b_s.len() - 1])
    };

    // Fallback when cuBLAS is unavailable: materialize on-device and run tiled CUDA matmul kernel.
    if !ctx.has_cublas() {
        let a_bshape = Shape::new(a_batch_dims);
        let b_bshape = Shape::new(b_batch_dims);
        let a_raw_bs = Strides::new(if a_was_1d { &[] } else { &a_s[..a_s.len() - 2] });
        let b_raw_bs = Strides::new(if b_was_1d { &[] } else { &b_s[..b_s.len() - 2] });
        let a_bstrides = a_raw_bs.expand(&a_bshape, &batch_shape)?;
        let b_bstrides = b_raw_bs.expand(&b_bshape, &batch_shape)?;

        let mut a_exp_dims = Vec::with_capacity(batch_shape.rank() + 2);
        a_exp_dims.extend_from_slice(batch_shape.dims());
        a_exp_dims.extend_from_slice(&[m, k]);
        let mut a_exp_st = Vec::with_capacity(batch_shape.rank() + 2);
        a_exp_st.extend_from_slice(a_bstrides.as_slice());
        a_exp_st.extend_from_slice(&[sa_r, sa_c]);
        let a_exp_shape = Shape::from(a_exp_dims);
        let a_exp_strides = Strides::new(&a_exp_st);

        let mut b_exp_dims = Vec::with_capacity(batch_shape.rank() + 2);
        b_exp_dims.extend_from_slice(batch_shape.dims());
        b_exp_dims.extend_from_slice(&[k, n]);
        let mut b_exp_st = Vec::with_capacity(batch_shape.rank() + 2);
        b_exp_st.extend_from_slice(b_bstrides.as_slice());
        b_exp_st.extend_from_slice(&[sb_r, sb_c]);
        let b_exp_shape = Shape::from(b_exp_dims);
        let b_exp_strides = Strides::new(&b_exp_st);

        let (a_ref, a_off) = materialize_cuda_expanded(ctx, a, &a_exp_shape, &a_exp_strides, OP)?;
        let (b_ref, b_off) = materialize_cuda_expanded(ctx, b, &b_exp_shape, &b_exp_strides, OP)?;

        let mut out = ctx.alloc_zeroed(out_bytes)?;
        ctx.launch_matmul_tiled(
            a_ref.as_buf(),
            b_ref.as_buf(),
            &mut out,
            a_off,
            b_off,
            batch_total,
            m,
            k,
            n,
            a.dtype,
        )?;
        if alpha != 1.0 {
            out = cuda_scale_dense_f32(ctx, &out, out_numel, a.dtype, alpha)?;
        }
        return Ok((out_shape, out));
    }

    // Fast Path A: Flattened N-D @ 2D (or N-D @ 1D) -> single GEMM `[B_total * M, K] @ [K, N]`.
    if a.shape.rank() >= 3 && b.shape.rank() <= 2 {
        if let Some(flat_m) = batch_total
            .checked_mul(m)
            .filter(|&fm| i32::try_from(fm).is_ok())
        {
            let a_can_flatten = if a.is_contiguous() {
                Some(k.max(1))
            } else if (k <= 1 || sa_c == 1) && (m <= 1 || sa_r >= k) {
                let cand_lda = if m <= 1 { k.max(1) } else { sa_r.max(1) };
                let a_bs = &a_s[..a_s.len() - 2];
                if batch_total == 1
                    || uniform_batch_stride(a_batch_dims, a_bs) == m.checked_mul(cand_lda)
                {
                    Some(cand_lda)
                } else {
                    None
                }
            } else {
                None
            };
            let (a_ref, a_off, lda) = match a_can_flatten {
                Some(ld) => (CudaBufView::Borrowed(a_buf), a.offset, ld),
                None => (CudaBufView::Owned(ctx.run_contiguous_copy(a)?), 0, k.max(1)),
            };
            let (b_ref, b_off, trans_b, ldb) = match classify_2d_gemm_layout(k, n, sb_r, sb_c) {
                Some((tb, ld)) => (CudaBufView::Borrowed(b_buf), b.offset, tb, ld),
                None => (
                    CudaBufView::Owned(ctx.run_contiguous_copy(b)?),
                    0,
                    false,
                    n.max(1),
                ),
            };
            let mut out = ctx.alloc_uninit(out_bytes)?;
            ctx.cublas_gemm_row_major(
                a_ref.as_buf(),
                b_ref.as_buf(),
                &mut out,
                CublasGemmParams {
                    batch_count: 1,
                    m: flat_m,
                    n,
                    k,
                    a_offset: a_off,
                    b_offset: b_off,
                    c_offset: 0,
                    trans_a: false,
                    trans_b,
                    lda,
                    ldb,
                    ldc: n.max(1),
                    stride_a: 0,
                    stride_b: 0,
                    stride_c: 0,
                    alpha,
                    beta: 0.0,
                    dtype: a.dtype,
                },
            )?;
            return Ok((out_shape, out));
        }
    }

    // Fast Path B: 2D @ 2D (including 1D @ 1D, 1D @ 2D, 2D @ 1D) -> single zero-copy NN/NT/TN/TT GEMM.
    if batch_shape.rank() == 0 {
        let (a_ref, a_off, trans_a, lda) = match classify_2d_gemm_layout(m, k, sa_r, sa_c) {
            Some((ta, ld)) => (CudaBufView::Borrowed(a_buf), a.offset, ta, ld),
            None => (
                CudaBufView::Owned(ctx.run_contiguous_copy(a)?),
                0,
                false,
                k.max(1),
            ),
        };
        let (b_ref, b_off, trans_b, ldb) = match classify_2d_gemm_layout(k, n, sb_r, sb_c) {
            Some((tb, ld)) => (CudaBufView::Borrowed(b_buf), b.offset, tb, ld),
            None => (
                CudaBufView::Owned(ctx.run_contiguous_copy(b)?),
                0,
                false,
                n.max(1),
            ),
        };
        let mut out = ctx.alloc_uninit(out_bytes)?;
        ctx.cublas_gemm_row_major_mixed_c(
            a_ref.as_buf(),
            b_ref.as_buf(),
            &mut out,
            CublasGemmParams {
                batch_count: 1,
                m,
                n,
                k,
                a_offset: a_off,
                b_offset: b_off,
                c_offset: 0,
                trans_a,
                trans_b,
                lda,
                ldb,
                ldc: n.max(1),
                stride_a: 0,
                stride_b: 0,
                stride_c: 0,
                alpha,
                beta: 0.0,
                dtype: a.dtype,
            },
            out_dtype,
        )?;
        return Ok((out_shape, out));
    }

    // Fast Path C: 3D / N-D batched GEMM with arbitrary broadcasting & zero-copy transposed views.
    let a_bshape = Shape::new(a_batch_dims);
    let b_bshape = Shape::new(b_batch_dims);
    let a_raw_bs = Strides::new(if a_was_1d { &[] } else { &a_s[..a_s.len() - 2] });
    let b_raw_bs = Strides::new(if b_was_1d { &[] } else { &b_s[..b_s.len() - 2] });
    let a_bstrides = a_raw_bs.expand(&a_bshape, &batch_shape)?;
    let b_bstrides = b_raw_bs.expand(&b_bshape, &batch_shape)?;

    let a_zero_copy = classify_2d_gemm_layout(m, k, sa_r, sa_c).and_then(|(ta, ld)| {
        let bs = uniform_batch_stride(batch_shape.dims(), a_bstrides.as_slice())?;
        let bs_i64 = i64::try_from(bs).ok()?;
        Some((ta, ld, bs_i64))
    });
    let (a_ref, a_off, trans_a, lda, stride_a) = match a_zero_copy {
        Some((ta, ld, sa)) => (CudaBufView::Borrowed(a_buf), a.offset, ta, ld, sa),
        None => {
            let mut exp_dims = Vec::with_capacity(batch_shape.rank() + 2);
            exp_dims.extend_from_slice(batch_shape.dims());
            exp_dims.extend_from_slice(&[m, k]);
            let mut exp_st = Vec::with_capacity(batch_shape.rank() + 2);
            exp_st.extend_from_slice(a_bstrides.as_slice());
            exp_st.extend_from_slice(&[sa_r, sa_c]);
            let exp_shape = Shape::from(exp_dims);
            let exp_strides = Strides::new(&exp_st);
            let exp_view = TensorView {
                buf: a.buf,
                shape: &exp_shape,
                strides: &exp_strides,
                offset: a.offset,
                dtype: a.dtype,
            };
            let owned = ctx.run_contiguous_copy(exp_view)?;
            let mk = m
                .checked_mul(k)
                .and_then(|v| i64::try_from(v).ok())
                .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: m*k overflows i64")))?;
            (CudaBufView::Owned(owned), 0, false, k.max(1), mk)
        }
    };

    let b_zero_copy = classify_2d_gemm_layout(k, n, sb_r, sb_c).and_then(|(tb, ld)| {
        let bs = uniform_batch_stride(batch_shape.dims(), b_bstrides.as_slice())?;
        let bs_i64 = i64::try_from(bs).ok()?;
        Some((tb, ld, bs_i64))
    });
    let (b_ref, b_off, trans_b, ldb, stride_b) = match b_zero_copy {
        Some((tb, ld, sb)) => (CudaBufView::Borrowed(b_buf), b.offset, tb, ld, sb),
        None => {
            let mut exp_dims = Vec::with_capacity(batch_shape.rank() + 2);
            exp_dims.extend_from_slice(batch_shape.dims());
            exp_dims.extend_from_slice(&[k, n]);
            let mut exp_st = Vec::with_capacity(batch_shape.rank() + 2);
            exp_st.extend_from_slice(b_bstrides.as_slice());
            exp_st.extend_from_slice(&[sb_r, sb_c]);
            let exp_shape = Shape::from(exp_dims);
            let exp_strides = Strides::new(&exp_st);
            let exp_view = TensorView {
                buf: b.buf,
                shape: &exp_shape,
                strides: &exp_strides,
                offset: b.offset,
                dtype: b.dtype,
            };
            let owned = ctx.run_contiguous_copy(exp_view)?;
            let kn = k
                .checked_mul(n)
                .and_then(|v| i64::try_from(v).ok())
                .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: k*n overflows i64")))?;
            (CudaBufView::Owned(owned), 0, false, n.max(1), kn)
        }
    };

    let stride_c = m
        .checked_mul(n)
        .and_then(|v| i64::try_from(v).ok())
        .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: m*n overflows i64")))?;
    let mut out = ctx.alloc_uninit(out_bytes)?;
    ctx.cublas_gemm_row_major(
        a_ref.as_buf(),
        b_ref.as_buf(),
        &mut out,
        CublasGemmParams {
            batch_count: batch_total,
            m,
            n,
            k,
            a_offset: a_off,
            b_offset: b_off,
            c_offset: 0,
            trans_a,
            trans_b,
            lda,
            ldb,
            ldc: n.max(1),
            stride_a,
            stride_b,
            stride_c,
            alpha,
            beta: 0.0,
            dtype: a.dtype,
        },
    )?;
    Ok((out_shape, out))
}

/// Native zero-fallback CUDA N-D broadcasting `matmul_nd` for `F32`/`F16`/`BF16`.
pub(crate) fn run_cuda_matmul_nd(
    ord: usize,
    a: TensorView<'_>,
    b: TensorView<'_>,
) -> FireResult<(Shape, StorageBuffer)> {
    let ctx = cuda::cuda_context_for_ordinal(ord)?;
    let (shape, out) = cuda_matmul_nd_with_ctx(&ctx, a, b, 1.0)?;
    record_cuda_op(ord);
    Ok((shape, StorageBuffer::Cuda(out)))
}

/// Native zero-fallback CUDA `addmm(bias, mat1, mat2, beta, alpha)` for `F32`/`F16`/`BF16`.
pub(crate) fn run_cuda_addmm(
    ord: usize,
    bias: TensorView<'_>,
    mat1: TensorView<'_>,
    mat2: TensorView<'_>,
    beta: f64,
    alpha: f64,
) -> FireResult<(Shape, StorageBuffer)> {
    const OP: &str = "addmm";
    let out_shape = cpu::matmul::validate_addmm(bias.shape, mat1.shape, mat2.shape)?;
    let bias_exp = bias.strides.expand(bias.shape, &out_shape)?;
    let ctx = cuda::cuda_context_for_ordinal(ord)?;
    let _ = as_cuda_buf(bias.buf, OP)?;
    let _ = as_cuda_buf(mat1.buf, OP)?;
    let _ = as_cuda_buf(mat2.buf, OP)?;

    let out_numel = out_shape.checked_numel()?;
    let out_bytes = checked_byte_len(out_numel, mat1.dtype, OP)?;
    if out_numel == 0 {
        let out = ctx.alloc_zeroed(0)?;
        record_cuda_op(ord);
        return Ok((out_shape, StorageBuffer::Cuda(out)));
    }

    let k = mat1.shape.dims()[1];
    if beta == 0.0 {
        if k == 0 || alpha == 0.0 {
            let out = ctx.alloc_zeroed(out_bytes)?;
            record_cuda_op(ord);
            return Ok((out_shape, StorageBuffer::Cuda(out)));
        }
        let (sh, mm) = cuda_matmul_nd_with_ctx(&ctx, mat1, mat2, alpha as f32)?;
        record_cuda_op(ord);
        return Ok((sh, StorageBuffer::Cuda(mm)));
    }

    let contig_st = Strides::contiguous(&out_shape);
    if k == 0 || alpha == 0.0 {
        let out = if beta == 1.0 {
            let exp_view = TensorView {
                buf: bias.buf,
                shape: &out_shape,
                strides: &bias_exp,
                offset: bias.offset,
                dtype: bias.dtype,
            };
            ctx.run_contiguous_copy(exp_view)?
        } else {
            let mut buf = ctx.alloc_zeroed(out_bytes)?;
            ctx.launch_axpy_strided(
                &mut buf,
                &out_shape,
                &contig_st,
                0,
                bias.dtype,
                bias,
                beta as f32,
            )?;
            buf
        };
        record_cuda_op(ord);
        return Ok((out_shape, StorageBuffer::Cuda(out)));
    }

    let (sh, mut mm) = cuda_matmul_nd_with_ctx(&ctx, mat1, mat2, alpha as f32)?;
    ctx.launch_axpy_strided(&mut mm, &sh, &contig_st, 0, mat1.dtype, bias, beta as f32)?;
    record_cuda_op(ord);
    Ok((sh, StorageBuffer::Cuda(mm)))
}

/// Native zero-fallback CUDA 1D outer product `outer(a [M], b [N]) -> [M, N]` for `F32`/`F16`/`BF16`.
pub(crate) fn run_cuda_outer(
    ord: usize,
    a: TensorView<'_>,
    b: TensorView<'_>,
) -> FireResult<(Shape, StorageBuffer)> {
    if a.shape.rank() != 1 || b.shape.rank() != 1 {
        return Err(FireError::ShapeMismatch(
            "outer requires two 1D tensors".into(),
        ));
    }
    let a_shape = Shape::new(&[a.shape.dims()[0], 1]);
    let a_strides = Strides::new(&[a.strides.as_slice()[0], 0]);
    let b_shape = Shape::new(&[1, b.shape.dims()[0]]);
    let b_strides = Strides::new(&[0, b.strides.as_slice()[0]]);
    let a_col = TensorView {
        buf: a.buf,
        shape: &a_shape,
        strides: &a_strides,
        offset: a.offset,
        dtype: a.dtype,
    };
    let b_row = TensorView {
        buf: b.buf,
        shape: &b_shape,
        strides: &b_strides,
        offset: b.offset,
        dtype: b.dtype,
    };
    run_cuda_matmul_nd(ord, a_col, b_row)
}

fn cuda_reduce_dims_op_with_ctx(
    ctx: &CudaContext,
    cu_op: CudaReduceOp,
    x: TensorView<'_>,
    dims: &[usize],
    keepdim: bool,
) -> FireResult<(Shape, CudaBuffer)> {
    const OP: &str = "reduce_dims";
    let out_shape = cpu::reduce::reduce_dims_output_shape(x.shape, dims, keepdim)?;
    let reduce_count = cpu::reduce::reduce_dims_count(x.shape, dims);
    let _ = as_cuda_buf(x.buf, OP)?;

    if reduce_count == 0 && cu_op == CudaReduceOp::Max {
        return Err(FireError::InvalidArgument(
            "Cannot compute max over an empty dimension".into(),
        ));
    }

    let out_numel = out_shape.checked_numel()?;
    let out_bytes = checked_byte_len(out_numel, x.dtype, OP)?;
    if out_numel == 0 {
        return Ok((out_shape, ctx.alloc_zeroed(0)?));
    }
    if reduce_count == 0 {
        let mut out = ctx.alloc_zeroed(out_bytes)?;
        match cu_op {
            CudaReduceOp::Sum | CudaReduceOp::SumSquares => return Ok((out_shape, out)),
            CudaReduceOp::Mean | CudaReduceOp::Var => {
                let flat = Shape::new(&[out_numel]);
                let st = Strides::contiguous(&flat);
                ctx.run_fill_strided(&mut out, &flat, &st, 0, x.dtype, f64::NAN)?;
                return Ok((out_shape, out));
            }
            CudaReduceOp::Min => {
                let flat = Shape::new(&[out_numel]);
                let st = Strides::contiguous(&flat);
                ctx.run_fill_strided(&mut out, &flat, &st, 0, x.dtype, f64::INFINITY)?;
                return Ok((out_shape, out));
            }
            CudaReduceOp::Max => {
                return Err(FireError::InvalidArgument(
                    "Cannot compute max over an empty dimension".into(),
                ));
            }
        }
    }

    let mut axes: Vec<usize> = if dims.is_empty() {
        (0..x.shape.rank()).collect()
    } else {
        dims.to_vec()
    };
    axes.sort_unstable_by(|a, b| b.cmp(a));

    // Global reduction (including 0-D scalar): single contiguous axis reduction.
    if dims.is_empty() || axes.len() == x.shape.rank() {
        let (x_ref, x_off) = materialize_cuda_if_needed(ctx, x, OP)?;
        let mut out = ctx.alloc_uninit(out_bytes)?;
        ctx.launch_reduce_axis(
            x_ref.as_buf(),
            &mut out,
            x_off,
            1,
            x.shape.checked_numel()?,
            1,
            cu_op,
            x.dtype,
        )?;
        return Ok((out_shape, out));
    }

    // Multi-axis variance is non-associative across axes: compute two-pass
    // `Mean((x - Mean(x, dims, keepdim=true))^2, dims, keepdim)` natively on-device.
    if cu_op == CudaReduceOp::Var && axes.len() > 1 {
        let (mean_shape, mean_buf) =
            cuda_reduce_dims_op_with_ctx(ctx, CudaReduceOp::Mean, x, dims, true)?;
        let mean_sb = StorageBuffer::Cuda(mean_buf);
        let mean_st = Strides::contiguous(&mean_shape);
        let mean_view = TensorView {
            buf: &mean_sb,
            shape: &mean_shape,
            strides: &mean_st,
            offset: 0,
            dtype: x.dtype,
        };
        let x_numel = x.shape.checked_numel()?;
        let x_bytes = checked_byte_len(x_numel, x.dtype, OP)?;
        let diff_buf = if x.shape.rank() <= 8 {
            ctx.run_binary_broadcast(BinaryOp::Sub, x, mean_view, x.shape)?
        } else {
            let (x_ref, x_off) = materialize_cuda_if_needed(ctx, x, OP)?;
            let m_exp = mean_st.expand(&mean_shape, x.shape)?;
            let (m_ref, m_off) = materialize_cuda_expanded(ctx, mean_view, x.shape, &m_exp, OP)?;
            let mut diff = ctx.alloc_zeroed(x_bytes)?;
            ctx.launch_binary_dense(
                x_ref.as_buf(),
                m_ref.as_buf(),
                &mut diff,
                x_off,
                m_off,
                x_numel,
                BinaryOp::Sub,
                x.dtype,
            )?;
            diff
        };
        let mut sq_buf = ctx.alloc_zeroed(x_bytes)?;
        ctx.launch_unary(&diff_buf, &mut sq_buf, 0, x_numel, UnaryOp::Square, x.dtype)?;
        let sq_sb = StorageBuffer::Cuda(sq_buf);
        let sq_st = Strides::contiguous(x.shape);
        let sq_view = TensorView {
            buf: &sq_sb,
            shape: x.shape,
            strides: &sq_st,
            offset: 0,
            dtype: x.dtype,
        };
        return cuda_reduce_dims_op_with_ctx(ctx, CudaReduceOp::Mean, sq_view, dims, keepdim);
    }

    // Associative multi-axis reduction (`Sum`, `Mean`, `Max`, `Min`) or single-axis `Var`:
    // coalesce contiguous reduced axes into a single parallel reduction pass whenever possible.
    let (mut cur_ref, mut cur_off) = materialize_cuda_if_needed(ctx, x, OP)?;
    if let (Some(&max_ax), Some(&min_ax)) = (axes.first(), axes.last()) {
        if axes.len() > 1 && cu_op != CudaReduceOp::Var && max_ax - min_ax + 1 == axes.len() {
            let dims_sl = x.shape.dims();
            let outer: usize = dims_sl[..min_ax].iter().product();
            let axis: usize = dims_sl[min_ax..=max_ax].iter().product();
            let inner: usize = dims_sl[max_ax + 1..].iter().product();
            let mut out = ctx.alloc_uninit(out_bytes)?;
            ctx.launch_reduce_axis(
                cur_ref.as_buf(),
                &mut out,
                cur_off,
                outer,
                axis,
                inner,
                cu_op,
                x.dtype,
            )?;
            return Ok((out_shape, out));
        }
    }
    let mut cur_dims = x.shape.dims().to_vec();
    for &ax in &axes {
        let outer: usize = cur_dims[..ax].iter().product();
        let axis = cur_dims[ax];
        let inner: usize = cur_dims[ax + 1..].iter().product();
        let next_elems = outer
            .checked_mul(inner)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: outer*inner overflow")))?;
        let next_bytes = checked_byte_len(next_elems, x.dtype, OP)?;
        let mut next_buf = if next_bytes == 0 {
            ctx.alloc_zeroed(0)?
        } else {
            ctx.alloc_uninit(next_bytes)?
        };
        ctx.launch_reduce_axis(
            cur_ref.as_buf(),
            &mut next_buf,
            cur_off,
            outer,
            axis,
            inner,
            cu_op,
            x.dtype,
        )?;
        if keepdim {
            cur_dims[ax] = 1;
        } else {
            cur_dims.remove(ax);
        }
        cur_ref = CudaBufView::Owned(next_buf);
        cur_off = 0;
    }

    match cur_ref {
        CudaBufView::Owned(buf) => Ok((out_shape, buf)),
        CudaBufView::Borrowed(_) => Ok((out_shape, ctx.run_contiguous_copy(x)?)),
    }
}

/// Native zero-fallback CUDA multi-axis reduction (`F32`/`F16`/`BF16`, plus `I16` `Sum`/`Max`).
pub(crate) fn run_cuda_reduce_dims(
    ord: usize,
    op: ReduceOp,
    x: TensorView<'_>,
    dims: &[usize],
    keepdim: bool,
) -> FireResult<(Shape, StorageBuffer)> {
    let ctx = cuda::cuda_context_for_ordinal(ord)?;
    if x.dtype == DType::I16 {
        let op_code = match op {
            ReduceOp::Sum => 0u32,
            ReduceOp::Max => 2u32,
            ReduceOp::Mean | ReduceOp::Var => {
                return Err(FireError::DTypeMismatch(format!(
                    "reduce_dims {op:?} requires a floating-point dtype, got {}",
                    x.dtype
                )));
            }
        };
        let out_shape = cpu::reduce::reduce_dims_output_shape(x.shape, dims, keepdim)?;
        let reduce_count = cpu::reduce::reduce_dims_count(x.shape, dims);
        let _ = as_cuda_buf(x.buf, "reduce_dims")?;
        if reduce_count == 0 && op == ReduceOp::Max {
            return Err(FireError::InvalidArgument(
                "Cannot compute max over an empty dimension".into(),
            ));
        }
        let out_numel = out_shape.checked_numel()?;
        let out_bytes = checked_byte_len(out_numel, DType::I16, "reduce_dims")?;
        if out_numel == 0 || reduce_count == 0 {
            let out = ctx.alloc_zeroed(out_bytes)?;
            record_cuda_op(ord);
            return Ok((out_shape, StorageBuffer::Cuda(out)));
        }
        let mut axes: Vec<usize> = if dims.is_empty() {
            (0..x.shape.rank()).collect()
        } else {
            dims.to_vec()
        };
        axes.sort_unstable_by(|a, b| b.cmp(a));
        if axes.is_empty() {
            let out = ctx.run_contiguous_copy(x)?;
            record_cuda_op(ord);
            return Ok((out_shape, StorageBuffer::Cuda(out)));
        }
        let mut cur_buf = ctx.run_contiguous_copy(x)?;
        let mut cur_dims = x.shape.dims().to_vec();
        for &ax in &axes {
            let cur_shape = Shape::from(cur_dims.clone());
            let cur_st = Strides::contiguous(&cur_shape);
            let cur_sb = StorageBuffer::Cuda(cur_buf);
            let cur_view = TensorView {
                buf: &cur_sb,
                shape: &cur_shape,
                strides: &cur_st,
                offset: 0,
                dtype: DType::I16,
            };
            cur_buf = ctx.run_int_reduce17(cur_view, ax, op_code, DType::I16)?;
            if keepdim {
                cur_dims[ax] = 1;
            } else {
                cur_dims.remove(ax);
            }
        }
        record_cuda_op(ord);
        return Ok((out_shape, StorageBuffer::Cuda(cur_buf)));
    }

    let (shape, out) =
        cuda_reduce_dims_op_with_ctx(&ctx, CudaReduceOp::from(op), x, dims, keepdim)?;
    record_cuda_op(ord);
    Ok((shape, StorageBuffer::Cuda(out)))
}

/// Native zero-fallback CUDA `lp_norm` (`ord` in `{2.0, 1.0, +inf, -inf}`) for `F32`/`F16`/`BF16`.
pub(crate) fn run_cuda_lp_norm(
    dev_ord: usize,
    x: TensorView<'_>,
    ord: f64,
    dims: &[usize],
    keepdim: bool,
) -> FireResult<(Shape, StorageBuffer)> {
    const OP: &str = "lp_norm";
    let out_shape = cpu::reduce::reduce_dims_output_shape(x.shape, dims, keepdim)?;
    let reduce_count = cpu::reduce::reduce_dims_count(x.shape, dims);
    if reduce_count == 0 && (ord < 0.0 || ord == f64::INFINITY) {
        return Err(FireError::InvalidArgument(format!(
            "linalg.vector_norm cannot compute the {ord} norm over an empty dimension"
        )));
    }
    let ctx = cuda::cuda_context_for_ordinal(dev_ord)?;
    let x_buf = as_cuda_buf(x.buf, OP)?;

    let out_numel = out_shape.checked_numel()?;
    let out_bytes = checked_byte_len(out_numel, x.dtype, OP)?;
    if out_numel == 0 || reduce_count == 0 {
        let out = ctx.alloc_zeroed(out_bytes)?;
        record_cuda_op(dev_ord);
        return Ok((out_shape, StorageBuffer::Cuda(out)));
    }

    if ord == 2.0 && x.dtype == DType::F32 && x.is_contiguous() {
        let first_trailing_axis = x.shape.rank() - dims.len();
        let inner = match dims {
            [axis] => Some(x.shape.dims()[*axis + 1..].iter().product()),
            _ if dims.is_empty() || dims.iter().all(|&dim| dim >= first_trailing_axis) => Some(1),
            _ => None,
        };
        if let Some(inner) = inner {
            // Square during the load, preserving the original reduction order without
            // materializing a full F32 buffer (e.g. Muon's batched column norms).
            let mut sums = ctx.alloc_uninit(out_bytes)?;
            ctx.launch_reduce_axis(
                x_buf,
                &mut sums,
                x.offset,
                out_numel / inner,
                reduce_count,
                inner,
                CudaReduceOp::SumSquares,
                DType::F32,
            )?;
            let mut norms = ctx.alloc_uninit(out_bytes)?;
            ctx.launch_unary(&sums, &mut norms, 0, out_numel, UnaryOp::Sqrt, DType::F32)?;
            record_cuda_op(dev_ord);
            return Ok((out_shape, StorageBuffer::Cuda(norms)));
        }
    }

    // Compute in F32 to avoid intermediate F16 squaring overflow and preserve precision.
    let (x_f32_ref, x_f32_off) = if x.dtype == DType::F32 {
        materialize_cuda_if_needed(&ctx, x, OP)?
    } else {
        (CudaBufView::Owned(ctx.run_cast_dtype(x, DType::F32)?), 0)
    };
    let x_numel = x.shape.checked_numel()?;
    let work_bytes = checked_byte_len(x_numel, DType::F32, OP)?;
    let mut transformed = ctx.alloc_uninit(work_bytes)?;

    let (unary_op, reduce_op, need_sqrt) = if ord == 2.0 {
        (UnaryOp::Square, CudaReduceOp::Sum, true)
    } else if ord == 1.0 {
        (UnaryOp::Abs, CudaReduceOp::Sum, false)
    } else if ord == f64::INFINITY {
        (UnaryOp::Abs, CudaReduceOp::Max, false)
    } else {
        (UnaryOp::Abs, CudaReduceOp::Min, false)
    };

    ctx.launch_unary(
        x_f32_ref.as_buf(),
        &mut transformed,
        x_f32_off,
        x_numel,
        unary_op,
        DType::F32,
    )?;

    let t_sb = StorageBuffer::Cuda(transformed);
    let t_st = Strides::contiguous(x.shape);
    let t_view = TensorView {
        buf: &t_sb,
        shape: x.shape,
        strides: &t_st,
        offset: 0,
        dtype: DType::F32,
    };
    let (red_shape, red_buf) =
        cuda_reduce_dims_op_with_ctx(&ctx, reduce_op, t_view, dims, keepdim)?;

    let res_f32 = if need_sqrt {
        let mut sq = ctx.alloc_uninit(checked_byte_len(out_numel, DType::F32, OP)?)?;
        ctx.launch_unary(&red_buf, &mut sq, 0, out_numel, UnaryOp::Sqrt, DType::F32)?;
        sq
    } else {
        red_buf
    };

    let out_buf = if x.dtype == DType::F32 {
        res_f32
    } else {
        let r_sb = StorageBuffer::Cuda(res_f32);
        let r_st = Strides::contiguous(&red_shape);
        let r_view = TensorView {
            buf: &r_sb,
            shape: &red_shape,
            strides: &r_st,
            offset: 0,
            dtype: DType::F32,
        };
        ctx.run_cast_dtype(r_view, x.dtype)?
    };
    record_cuda_op(dev_ord);
    Ok((red_shape, StorageBuffer::Cuda(out_buf)))
}

/// Native zero-fallback CUDA concatenation along `dim` across all 17 dtypes (rank <= 8).
pub(crate) fn run_cuda_cat(
    ord: usize,
    views: &[TensorView<'_>],
    dim: usize,
) -> FireResult<(Shape, StorageBuffer)> {
    const OP: &str = "cat";
    let first = views.first().ok_or_else(|| {
        FireError::InvalidArgument("cat() expects a non-empty list of tensors".into())
    })?;
    let rank = first.shape.rank();
    if rank == 0 || dim >= rank {
        return Err(FireError::InvalidArgument(format!(
            "cat(): dim {dim} invalid for rank {rank}"
        )));
    }
    let ref_dims = first.shape.dims();
    let mut axis_total = 0usize;
    for v in views {
        if v.dtype != first.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "cat(): dtype mismatch ({} vs {})",
                first.dtype, v.dtype
            )));
        }
        if v.shape.rank() != rank {
            return Err(FireError::ShapeMismatch(format!(
                "cat(): rank mismatch (expected {rank}, got {})",
                v.shape.rank()
            )));
        }
        for (ax, (&e, &a)) in ref_dims.iter().zip(v.shape.dims()).enumerate() {
            if ax != dim && e != a {
                return Err(FireError::ShapeMismatch(format!(
                    "cat(): size mismatch at dim {ax} (expected {e}, got {a})"
                )));
            }
        }
        axis_total = axis_total
            .checked_add(v.shape.dims()[dim])
            .ok_or_else(|| FireError::InvalidArgument("cat(): output dim overflow".into()))?;
    }
    let mut out_dims = ref_dims.to_vec();
    out_dims[dim] = axis_total;
    let out_shape = Shape::try_new(&out_dims)?;
    let out_numel = out_shape.checked_numel()?;
    let elem_bytes = first.dtype.byte_size();
    let out_bytes = checked_byte_len(out_numel, first.dtype, OP)?;

    let ctx = cuda::cuda_context_for_ordinal(ord)?;
    // The destinations of the input slices partition the output, so every byte is written.
    let mut out = ctx.alloc_uninit(out_bytes)?;
    // Pool D2D copies use the default stream. Keep the kernel dispatch on custom streams.
    let use_dense_copy = dim == 0 && out.can_copy_async_on_default_stream();
    let out_strides = Strides::contiguous(&out_shape);
    let axis_stride = out_strides.as_slice()[dim];
    let mut axis_cursor = 0usize;

    for &v in views {
        let v_axis = v.shape.dims()[dim];
        let v_numel = v.shape.checked_numel()?;
        if v_numel > 0 {
            let (src_ref, src_off) = materialize_cuda_if_needed(&ctx, v, OP)?;
            let dst_offset = axis_cursor.checked_mul(axis_stride).ok_or_else(|| {
                FireError::OutOfBounds("cat(): destination offset overflow".into())
            })?;
            if use_dense_copy && v.is_contiguous() {
                let dst_bytes = checked_byte_len(dst_offset, first.dtype, OP)?;
                let src_bytes = src_off.checked_mul(elem_bytes).ok_or_else(|| {
                    FireError::OutOfBounds("cat(): source byte offset overflow".into())
                })?;
                let bytes = checked_byte_len(v_numel, first.dtype, OP)?;
                out.copy_from_device_range(dst_bytes, src_ref.as_buf(), src_bytes, bytes)?;
            } else {
                ctx.launch_copy_into_strided(
                    &mut out,
                    v.shape,
                    &out_strides,
                    dst_offset,
                    elem_bytes,
                    src_ref.as_buf(),
                    src_off,
                )?;
            }
        }
        axis_cursor += v_axis;
    }

    record_cuda_op(ord);
    Ok((out_shape, StorageBuffer::Cuda(out)))
}

/// Dispatches native zero-fallback constant N-D padding / negative cropping on `Device::Cuda`.
pub(crate) fn run_cuda_pad(
    ord: usize,
    x: TensorView<'_>,
    pad: &[isize],
    value: f64,
) -> FireResult<(Shape, StorageBuffer)> {
    const OP: &str = "pad";
    let out_shape = cpu::conv_pool::validate_pad(&x, pad)?;
    let out_numel = out_shape.checked_numel()?;
    let elem_bytes = x.dtype.byte_size();
    let out_bytes = checked_byte_len(out_numel, x.dtype, OP)?;

    let ctx = cuda::cuda_context_for_ordinal(ord)?;
    let mut out = ctx.alloc_zeroed(out_bytes)?;
    if out_numel == 0 {
        record_cuda_op(ord);
        return Ok((out_shape, StorageBuffer::Cuda(out)));
    }

    let out_strides = Strides::contiguous(&out_shape);
    if value.to_bits() != 0 {
        ctx.run_fill_strided(&mut out, &out_shape, &out_strides, 0, x.dtype, value)?;
    }

    let rank = x.shape.rank();
    let l_pad = pad.len() / 2;
    let l_diff = rank - l_pad;
    let in_dims = x.shape.dims();
    let in_strides = x.strides.as_slice();
    let out_s = out_strides.as_slice();

    let mut copy_dims = Vec::with_capacity(rank);
    let mut src_offset = x.offset;
    let mut dst_offset = 0usize;
    let mut copy_numel = 1usize;

    for d in 0..rank {
        let (left, right) = if d >= l_diff {
            let pad_idx = 2 * (rank - 1 - d);
            (pad[pad_idx] as i128, pad[pad_idx + 1] as i128)
        } else {
            (0i128, 0i128)
        };
        let crop_l = (-left).max(0) as usize;
        let crop_r = (-right).max(0) as usize;
        let out_start = left.max(0) as usize;
        let len = in_dims[d].saturating_sub(crop_l).saturating_sub(crop_r);
        copy_dims.push(len);
        copy_numel = copy_numel
            .checked_mul(len)
            .ok_or_else(|| FireError::OutOfBounds("pad(): copy numel overflow".into()))?;
        if len > 0 {
            src_offset =
                src_offset
                    .checked_add(crop_l.checked_mul(in_strides[d]).ok_or_else(|| {
                        FireError::OutOfBounds("pad(): src offset overflow".into())
                    })?)
                    .ok_or_else(|| FireError::OutOfBounds("pad(): src offset overflow".into()))?;
            dst_offset =
                dst_offset
                    .checked_add(out_start.checked_mul(out_s[d]).ok_or_else(|| {
                        FireError::OutOfBounds("pad(): dst offset overflow".into())
                    })?)
                    .ok_or_else(|| FireError::OutOfBounds("pad(): dst offset overflow".into()))?;
        }
    }

    if copy_numel > 0 {
        let copy_shape = Shape::try_new(&copy_dims)?;
        let src_sub = TensorView {
            buf: x.buf,
            shape: &copy_shape,
            strides: x.strides,
            offset: src_offset,
            dtype: x.dtype,
        };
        let (src_ref, src_off) = materialize_cuda_if_needed(&ctx, src_sub, OP)?;
        ctx.launch_copy_into_strided(
            &mut out,
            &copy_shape,
            &out_strides,
            dst_offset,
            elem_bytes,
            src_ref.as_buf(),
            src_off,
        )?;
    }

    record_cuda_op(ord);
    Ok((out_shape, StorageBuffer::Cuda(out)))
}

/// Runs a single-buffer CPU fallback for `Device::Cuda` / `Device::Rocm`, checking device
/// context availability first, recording the fallback, and uploading bytes back to the device.
pub(crate) fn run_discrete_gpu_host_fallback<F>(
    device: Device,
    cpu_fn: F,
) -> FireResult<StorageBuffer>
where
    F: FnOnce() -> FireResult<PooledCpuBuffer>,
{
    ensure_discrete_gpu_ready(device)?;
    let cpu_out = cpu_fn()?;
    let gpu = upload_to_discrete_gpu(device, cpu_out.as_slice())?;
    record_fallback_op();
    Ok(gpu)
}

/// Runs a `(Shape, PooledCpuBuffer)` CPU fallback for `Device::Cuda` / `Device::Rocm`.
pub(crate) fn run_discrete_gpu_host_fallback_shaped<F>(
    device: Device,
    cpu_fn: F,
) -> FireResult<(Shape, StorageBuffer)>
where
    F: FnOnce() -> FireResult<(Shape, PooledCpuBuffer)>,
{
    ensure_discrete_gpu_ready(device)?;
    let (shape, cpu_out) = cpu_fn()?;
    let gpu = upload_to_discrete_gpu(device, cpu_out.as_slice())?;
    record_fallback_op();
    Ok((shape, gpu))
}

/// Runs a `(PooledCpuBuffer, PooledCpuBuffer)` CPU fallback for `Device::Cuda` / `Device::Rocm`.
pub(crate) fn run_discrete_gpu_host_fallback_pair<F>(
    device: Device,
    cpu_fn: F,
) -> FireResult<(StorageBuffer, StorageBuffer)>
where
    F: FnOnce() -> FireResult<(PooledCpuBuffer, PooledCpuBuffer)>,
{
    ensure_discrete_gpu_ready(device)?;
    let (a, b) = cpu_fn()?;
    let ga = upload_to_discrete_gpu(device, a.as_slice())?;
    let gb = upload_to_discrete_gpu(device, b.as_slice())?;
    record_fallback_op();
    Ok((ga, gb))
}

/// Runs an `(Option<PooledCpuBuffer>, Option<PooledCpuBuffer>)` CPU fallback for `Device::Cuda` / `Device::Rocm`.
pub(crate) fn run_discrete_gpu_host_fallback_opt_pair<F>(
    device: Device,
    cpu_fn: F,
) -> FireResult<(Option<StorageBuffer>, Option<StorageBuffer>)>
where
    F: FnOnce() -> FireResult<(Option<PooledCpuBuffer>, Option<PooledCpuBuffer>)>,
{
    ensure_discrete_gpu_ready(device)?;
    let (a, b) = cpu_fn()?;
    let ga = a
        .as_ref()
        .map(|buf| upload_to_discrete_gpu(device, buf.as_slice()))
        .transpose()?;
    let gb = b
        .as_ref()
        .map(|buf| upload_to_discrete_gpu(device, buf.as_slice()))
        .transpose()?;
    record_fallback_op();
    Ok((ga, gb))
}

/// Runs a `(Shape, PooledCpuBuffer, PooledCpuBuffer)` CPU fallback for `Device::Cuda` / `Device::Rocm`.
pub(crate) fn run_discrete_gpu_host_fallback_shaped_pair<F>(
    device: Device,
    cpu_fn: F,
) -> FireResult<(Shape, StorageBuffer, StorageBuffer)>
where
    F: FnOnce() -> FireResult<(Shape, PooledCpuBuffer, PooledCpuBuffer)>,
{
    ensure_discrete_gpu_ready(device)?;
    let (shape, a, b) = cpu_fn()?;
    let ga = upload_to_discrete_gpu(device, a.as_slice())?;
    let gb = upload_to_discrete_gpu(device, b.as_slice())?;
    record_fallback_op();
    Ok((shape, ga, gb))
}

/// Runs a `(PooledCpuBuffer, PooledCpuBuffer, PooledCpuBuffer)` CPU fallback for `Device::Cuda` / `Device::Rocm`.
pub(crate) fn run_discrete_gpu_host_fallback_triple<F>(
    device: Device,
    cpu_fn: F,
) -> FireResult<(StorageBuffer, StorageBuffer, StorageBuffer)>
where
    F: FnOnce() -> FireResult<(PooledCpuBuffer, PooledCpuBuffer, PooledCpuBuffer)>,
{
    ensure_discrete_gpu_ready(device)?;
    let (a, b, c) = cpu_fn()?;
    let ga = upload_to_discrete_gpu(device, a.as_slice())?;
    let gb = upload_to_discrete_gpu(device, b.as_slice())?;
    let gc = upload_to_discrete_gpu(device, c.as_slice())?;
    record_fallback_op();
    Ok((ga, gb, gc))
}

/// Runs a `(PooledCpuBuffer, PooledCpuBuffer, Option<PooledCpuBuffer>)` CPU fallback for
/// `Device::Cuda` / `Device::Rocm`.
pub(crate) fn run_discrete_gpu_host_fallback_pair_opt<F>(
    device: Device,
    cpu_fn: F,
) -> FireResult<(StorageBuffer, StorageBuffer, Option<StorageBuffer>)>
where
    F: FnOnce() -> FireResult<(PooledCpuBuffer, PooledCpuBuffer, Option<PooledCpuBuffer>)>,
{
    ensure_discrete_gpu_ready(device)?;
    let (a, b, c) = cpu_fn()?;
    let ga = upload_to_discrete_gpu(device, a.as_slice())?;
    let gb = upload_to_discrete_gpu(device, b.as_slice())?;
    let gc = c
        .as_ref()
        .map(|buf| upload_to_discrete_gpu(device, buf.as_slice()))
        .transpose()?;
    record_fallback_op();
    Ok((ga, gb, gc))
}

/// Runs a scalar-returning CPU fallback (e.g., `f32`, `usize`) for `Device::Cuda` / `Device::Rocm`.
pub(crate) fn run_discrete_gpu_host_fallback_scalar<T, F>(
    device: Device,
    cpu_fn: F,
) -> FireResult<T>
where
    F: FnOnce() -> FireResult<T>,
{
    ensure_discrete_gpu_ready(device)?;
    let val = cpu_fn()?;
    record_fallback_op();
    Ok(val)
}

/// Runs a custom-tuple CPU fallback for `Device::Cuda` / `Device::Rocm` with caller-provided
/// upload mapping closure `map_fn(cpu_result, device) -> FireResult<R>`.
pub(crate) fn run_discrete_gpu_host_fallback_with<T, R, F, M>(
    device: Device,
    cpu_fn: F,
    map_fn: M,
) -> FireResult<R>
where
    F: FnOnce() -> FireResult<T>,
    M: FnOnce(T, Device) -> FireResult<R>,
{
    ensure_discrete_gpu_ready(device)?;
    let cpu_res = cpu_fn()?;
    let out = map_fn(cpu_res, device)?;
    record_fallback_op();
    Ok(out)
}

// ============================================================================
// Core 16 `lib.rs` Dispatchers
// ============================================================================

pub(crate) fn run_cuda_or_rocm_materialize(view: TensorView<'_>) -> FireResult<StorageBuffer> {
    let dev = view.device();
    ensure_discrete_gpu_ready(dev)?;
    let need_bytes = checked_byte_len(view.numel(), view.dtype, "materialize_contiguous")?;
    if view.is_dense_zero_offset() && view.buf.byte_len() == need_bytes {
        match dev {
            Device::Cuda(ord) => {
                let ctx = cuda::cuda_context_for_ordinal(ord)?;
                let src = as_cuda_buf(view.buf, "materialize_contiguous")?;
                let mut out = if need_bytes == 0 {
                    ctx.alloc_zeroed(0)?
                } else {
                    ctx.alloc_uninit(need_bytes)?
                };
                ctx.copy_device_to_device(src, &mut out)?;
                record_cuda_op(ord);
                return Ok(StorageBuffer::Cuda(out));
            }
            Device::Rocm(ord) => {
                let ctx = rocm_dispatch_context(ord)?;
                let src = as_rocm_buf(view.buf, "materialize_contiguous")?;
                let mut out = ctx.alloc_zeroed(need_bytes)?;
                ctx.copy_device_to_device(&mut out, src)?;
                record_rocm_op(ord);
                return Ok(StorageBuffer::Rocm(out));
            }
            other => return Err(unsupported_device_err(other)),
        }
    }
    dispatch_cuda_rocm_wave13::run_contiguous_copy_gpu(view)
}

pub(crate) fn run_cuda_or_rocm_unary(op: UnaryOp, x: TensorView<'_>) -> FireResult<StorageBuffer> {
    let dev = x.device();
    ensure_discrete_gpu_ready(dev)?;
    match dev {
        Device::Cuda(ord) => {
            let cuda_ok = is_discrete_gpu_native_float(x.dtype)
                || (is_discrete_gpu_wave13_int(x.dtype)
                    && matches!(
                        op,
                        UnaryOp::Neg
                            | UnaryOp::Abs
                            | UnaryOp::Sign
                            | UnaryOp::Relu
                            | UnaryOp::Square
                    ));
            if cuda_ok {
                let ctx = cuda::cuda_context_for_ordinal(ord)?;
                let n = x.numel();
                let bytes = checked_byte_len(n, x.dtype, "unary")?;
                let (x_ref, x_off) = materialize_cuda_if_needed(&ctx, x, "unary")?;
                let mut out = if n == 0 {
                    ctx.alloc_zeroed(0)?
                } else {
                    ctx.alloc_uninit(bytes)?
                };
                ctx.launch_unary(x_ref.as_buf(), &mut out, x_off, n, op, x.dtype)?;
                record_cuda_op(ord);
                return Ok(StorageBuffer::Cuda(out));
            }
        }
        Device::Rocm(ord) => {
            let native_ok = is_discrete_gpu_native_float(x.dtype)
                || (x.dtype == DType::I16
                    && matches!(op, UnaryOp::Neg | UnaryOp::Abs | UnaryOp::Sign));
            if x.is_contiguous() && native_ok {
                let n = x.numel();
                let bytes = checked_byte_len(n, x.dtype, "unary")?;
                let ctx = rocm_dispatch_context(ord)?;
                let x_buf = as_rocm_buf(x.buf, "unary")?;
                let mut out = ctx.alloc_zeroed(bytes)?;
                ctx.launch_unary(x_buf, &mut out, x.offset, n, op, x.dtype)?;
                record_rocm_op(ord);
                return Ok(StorageBuffer::Rocm(out));
            }
        }
        other => return Err(unsupported_device_err(other)),
    }
    run_discrete_gpu_host_fallback(dev, || {
        let hx = host_copy_buffer(x)?;
        cpu::elementwise::run_unary(cpu_pool(), op, rebind_view(x, &hx))
    })
}

pub(crate) fn run_cuda_or_rocm_binary(
    op: BinaryOp,
    a: TensorView<'_>,
    b: TensorView<'_>,
    out_shape: &Shape,
) -> FireResult<StorageBuffer> {
    let dev = a.device();
    ensure_discrete_gpu_ready(dev)?;
    match dev {
        Device::Cuda(ord) => {
            let cuda_ok = a.dtype == b.dtype
                && (is_discrete_gpu_native_float(a.dtype) || is_discrete_gpu_wave13_int(a.dtype));
            if cuda_ok {
                let ctx = cuda::cuda_context_for_ordinal(ord)?;
                if a.shape == out_shape
                    && b.shape == out_shape
                    && a.is_contiguous()
                    && b.is_contiguous()
                {
                    let n = out_shape.checked_numel()?;
                    let bytes = checked_byte_len(n, a.dtype, "binary")?;
                    let a_buf = as_cuda_buf(a.buf, "binary")?;
                    let b_buf = as_cuda_buf(b.buf, "binary")?;
                    let mut out = if n == 0 {
                        ctx.alloc_zeroed(0)?
                    } else {
                        ctx.alloc_uninit(bytes)?
                    };
                    ctx.launch_binary_dense(
                        a_buf, b_buf, &mut out, a.offset, b.offset, n, op, a.dtype,
                    )?;
                    record_cuda_op(ord);
                    return Ok(StorageBuffer::Cuda(out));
                }
                if out_shape.rank() <= 8 {
                    let out = ctx.run_binary_broadcast(op, a, b, out_shape)?;
                    record_cuda_op(ord);
                    return Ok(StorageBuffer::Cuda(out));
                }
                let a_exp = a.strides.expand(a.shape, out_shape)?;
                let b_exp = b.strides.expand(b.shape, out_shape)?;
                let (a_ref, a_off) =
                    materialize_cuda_expanded(&ctx, a, out_shape, &a_exp, "binary")?;
                let (b_ref, b_off) =
                    materialize_cuda_expanded(&ctx, b, out_shape, &b_exp, "binary")?;
                let n = out_shape.checked_numel()?;
                let bytes = checked_byte_len(n, a.dtype, "binary")?;
                let mut out = if n == 0 {
                    ctx.alloc_zeroed(0)?
                } else {
                    ctx.alloc_uninit(bytes)?
                };
                ctx.launch_binary_dense(
                    a_ref.as_buf(),
                    b_ref.as_buf(),
                    &mut out,
                    a_off,
                    b_off,
                    n,
                    op,
                    a.dtype,
                )?;
                record_cuda_op(ord);
                return Ok(StorageBuffer::Cuda(out));
            }
        }
        Device::Rocm(ord) => {
            let native_ok = is_discrete_gpu_native_float(a.dtype)
                || (a.dtype == DType::I16
                    && matches!(
                        op,
                        BinaryOp::Add
                            | BinaryOp::Sub
                            | BinaryOp::Mul
                            | BinaryOp::Maximum
                            | BinaryOp::Minimum
                    ));
            if a.shape == out_shape
                && b.shape == out_shape
                && a.is_contiguous()
                && b.is_contiguous()
                && a.dtype == b.dtype
                && native_ok
            {
                let n = out_shape.numel();
                let bytes = checked_byte_len(n, a.dtype, "binary")?;
                let ctx = rocm_dispatch_context(ord)?;
                let a_buf = as_rocm_buf(a.buf, "binary")?;
                let b_buf = as_rocm_buf(b.buf, "binary")?;
                let mut out = ctx.alloc_zeroed(bytes)?;
                ctx.launch_binary_dense(
                    a_buf, b_buf, &mut out, a.offset, b.offset, n, op, a.dtype,
                )?;
                record_rocm_op(ord);
                return Ok(StorageBuffer::Rocm(out));
            }
        }
        other => return Err(unsupported_device_err(other)),
    }
    run_discrete_gpu_host_fallback(dev, || {
        let ha = host_copy_buffer(a)?;
        let hb = host_copy_buffer(b)?;
        cpu::elementwise::run_binary(
            cpu_pool(),
            op,
            rebind_view(a, &ha),
            rebind_view(b, &hb),
            out_shape,
        )
    })
}

pub(crate) fn run_cuda_or_rocm_reduce(
    op: ReduceOp,
    x: TensorView<'_>,
    dim: usize,
    keepdim: bool,
) -> FireResult<(Shape, StorageBuffer)> {
    let dev = x.device();
    ensure_discrete_gpu_ready(dev)?;
    let out_shape = cpu::reduce::reduce_output_shape(x.shape, dim, keepdim)?;
    let dims = x.shape.dims();
    let axis = dims[dim];
    if x.dtype == DType::I16 && matches!(op, ReduceOp::Sum | ReduceOp::Max) && axis > 0 {
        let op_code = match op {
            ReduceOp::Sum => 0u32,
            ReduceOp::Max => 2u32,
            ReduceOp::Mean | ReduceOp::Var => 0u32,
        };
        return dispatch_cuda_rocm_wave13::run_int_reduce17_gpu(
            x,
            dim,
            keepdim,
            op_code,
            DType::I16,
        );
    }
    if is_discrete_gpu_native_float(x.dtype) {
        let outer: usize = dims[..dim].iter().product();
        let inner: usize = dims[dim + 1..].iter().product();
        let out_bytes = checked_byte_len(out_shape.numel(), x.dtype, "reduce")?;
        match dev {
            Device::Cuda(ord) => {
                if axis == 0 && matches!(op, ReduceOp::Max) {
                    return Err(FireError::InvalidArgument(
                        "Cannot compute max over an empty dimension".into(),
                    ));
                }
                let ctx = cuda::cuda_context_for_ordinal(ord)?;
                let (x_ref, x_off) = materialize_cuda_if_needed(&ctx, x, "reduce")?;
                let mut out = ctx.alloc_zeroed(out_bytes)?;
                ctx.launch_reduce_axis(
                    x_ref.as_buf(),
                    &mut out,
                    x_off,
                    outer,
                    axis,
                    inner,
                    CudaReduceOp::from(op),
                    x.dtype,
                )?;
                record_cuda_op(ord);
                return Ok((out_shape, StorageBuffer::Cuda(out)));
            }
            Device::Rocm(ord) if x.is_contiguous() && axis > 0 => {
                let ctx = rocm_dispatch_context(ord)?;
                let x_buf = as_rocm_buf(x.buf, "reduce")?;
                let mut out = ctx.alloc_zeroed(out_bytes)?;
                ctx.launch_reduce_axis(x_buf, &mut out, x.offset, outer, axis, inner, op, x.dtype)?;
                record_rocm_op(ord);
                return Ok((out_shape, StorageBuffer::Rocm(out)));
            }
            Device::Rocm(_) => {}
            other => return Err(unsupported_device_err(other)),
        }
    }
    run_discrete_gpu_host_fallback_shaped(dev, || {
        let hx = host_copy_buffer(x)?;
        cpu::reduce::run_reduce(cpu_pool(), op, rebind_view(x, &hx), dim, keepdim)
    })
}

pub(crate) fn run_cuda_or_rocm_argmax(
    x: TensorView<'_>,
    dim: usize,
    keepdim: bool,
) -> FireResult<(Shape, StorageBuffer)> {
    run_discrete_gpu_host_fallback_shaped(x.device(), || {
        let hx = host_copy_buffer(x)?;
        cpu::reduce::run_argmax(cpu_pool(), rebind_view(x, &hx), dim, keepdim)
    })
}

pub(crate) fn run_cuda_or_rocm_softmax(
    x: TensorView<'_>,
    dim: usize,
    log: bool,
) -> FireResult<StorageBuffer> {
    let dev = x.device();
    ensure_discrete_gpu_ready(dev)?;
    if is_discrete_gpu_native_float(x.dtype) {
        let dims = x.shape.dims();
        let outer: usize = dims[..dim].iter().product();
        let axis = dims[dim];
        let inner: usize = dims[dim + 1..].iter().product();
        let bytes = checked_byte_len(x.numel(), x.dtype, "softmax")?;
        match dev {
            Device::Cuda(ord) => {
                let ctx = cuda::cuda_context_for_ordinal(ord)?;
                let (x_ref, x_off) = materialize_cuda_if_needed(&ctx, x, "softmax")?;
                let mut out = ctx.alloc_zeroed(bytes)?;
                ctx.launch_softmax(
                    x_ref.as_buf(),
                    &mut out,
                    x_off,
                    outer,
                    axis,
                    inner,
                    log,
                    x.dtype,
                )?;
                record_cuda_op(ord);
                return Ok(StorageBuffer::Cuda(out));
            }
            Device::Rocm(ord) if x.is_contiguous() => {
                let ctx = rocm_dispatch_context(ord)?;
                let x_buf = as_rocm_buf(x.buf, "softmax")?;
                let mut out = ctx.alloc_zeroed(bytes)?;
                ctx.launch_softmax(x_buf, &mut out, x.offset, outer, axis, inner, log, x.dtype)?;
                record_rocm_op(ord);
                return Ok(StorageBuffer::Rocm(out));
            }
            Device::Rocm(_) => {}
            other => return Err(unsupported_device_err(other)),
        }
    }
    run_discrete_gpu_host_fallback(dev, || {
        let hx = host_copy_buffer(x)?;
        cpu::reduce::run_softmax(cpu_pool(), rebind_view(x, &hx), dim, log)
    })
}

pub(crate) fn run_cuda_or_rocm_matmul(
    a: TensorView<'_>,
    b: TensorView<'_>,
) -> FireResult<(Shape, StorageBuffer)> {
    let dev = a.device();
    ensure_discrete_gpu_ready(dev)?;
    let out_shape = Shape::matmul_output(a.shape, b.shape)?;

    if let Device::Cuda(ord) = dev {
        if is_discrete_gpu_native_float(a.dtype) {
            return run_cuda_matmul_nd(ord, a, b);
        }
    }

    let a_dims = a.shape.dims();
    let b_dims = b.shape.dims();
    let native_dims = if a_dims.len() == 2 && b_dims.len() == 2 {
        Some((1usize, a_dims[0], a_dims[1], b_dims[1], true))
    } else if a_dims.len() == 3 && b_dims.len() == 3 && a_dims[0] == b_dims[0] {
        Some((a_dims[0], a_dims[1], a_dims[2], b_dims[2], false))
    } else {
        None
    };

    if let Some((batch, m, k, n, is_2d)) = native_dims {
        if a.is_contiguous() && b.is_contiguous() && is_discrete_gpu_native_float(a.dtype) {
            if let Device::Rocm(ord) = dev {
                let out_bytes = checked_byte_len(out_shape.numel(), a.dtype, "matmul")?;
                let ctx = rocm_dispatch_context(ord)?;
                let a_buf = as_rocm_buf(a.buf, "matmul")?;
                let b_buf = as_rocm_buf(b.buf, "matmul")?;
                let mut out = ctx.alloc_zeroed(out_bytes)?;
                if is_2d
                    && a.dtype == DType::F32
                    && a.offset == 0
                    && b.offset == 0
                    && ctx.has_hipblas()
                {
                    ctx.hipblas_sgemm_row_major(a_buf, b_buf, &mut out, m, n, k, 1.0, 0.0)?;
                } else {
                    ctx.launch_matmul_tiled(
                        a_buf, b_buf, &mut out, a.offset, b.offset, batch, m, k, n, a.dtype,
                    )?;
                }
                record_rocm_op(ord);
                return Ok((out_shape, StorageBuffer::Rocm(out)));
            }
        }
    }

    run_discrete_gpu_host_fallback_shaped(dev, || {
        let ha = host_copy_buffer(a)?;
        let hb = host_copy_buffer(b)?;
        cpu::matmul::run_matmul(cpu_pool(), rebind_view(a, &ha), rebind_view(b, &hb))
    })
}

pub(crate) fn run_cuda_or_rocm_rms_norm_opt(
    x: TensorView<'_>,
    weight: Option<TensorView<'_>>,
    eps: f32,
) -> FireResult<StorageBuffer> {
    let dev = x.device();
    ensure_discrete_gpu_ready(dev)?;
    let Some(&dim) = x.shape.dims().last() else {
        return Err(FireError::ShapeMismatch(
            "RMSNorm requires input rank >= 1".into(),
        ));
    };
    if let Some(w) = weight {
        if w.shape.dims() != [dim] {
            return Err(FireError::ShapeMismatch(format!(
                "RMSNorm weight shape {} must match last dim [{dim}]",
                w.shape
            )));
        }
    }
    if is_discrete_gpu_native_float(x.dtype) {
        let rows = x.numel().checked_div(dim).unwrap_or(0);
        let bytes = checked_byte_len(x.numel(), x.dtype, "rms_norm")?;
        match dev {
            Device::Cuda(ord) => {
                let ctx = cuda::cuda_context_for_ordinal(ord)?;
                let (x_ref, x_off) = materialize_cuda_if_needed(&ctx, x, "rms_norm")?;
                let (w_ref, w_off) = match weight {
                    Some(w) => {
                        let (r, off) = materialize_cuda_if_needed(&ctx, w, "rms_norm")?;
                        (Some(r), off)
                    }
                    None => (None, 0),
                };
                let mut out = ctx.alloc_zeroed(bytes)?;
                ctx.launch_rms_norm(
                    x_ref.as_buf(),
                    w_ref.as_ref().map(CudaBufView::as_buf),
                    &mut out,
                    x_off,
                    w_off,
                    rows,
                    dim,
                    eps,
                    x.dtype,
                )?;
                record_cuda_op(ord);
                return Ok(StorageBuffer::Cuda(out));
            }
            Device::Rocm(ord) if x.is_contiguous() && weight.is_none_or(|w| w.is_contiguous()) => {
                let ctx = rocm_dispatch_context(ord)?;
                let x_buf = as_rocm_buf(x.buf, "rms_norm")?;
                let w_buf = weight.map(|w| as_rocm_buf(w.buf, "rms_norm")).transpose()?;
                let w_off = weight.map_or(0, |w| w.offset);
                let mut out = ctx.alloc_zeroed(bytes)?;
                ctx.launch_rms_norm(
                    x_buf, w_buf, &mut out, x.offset, w_off, rows, dim, eps, x.dtype,
                )?;
                record_rocm_op(ord);
                return Ok(StorageBuffer::Rocm(out));
            }
            Device::Rocm(_) => {}
            other => return Err(unsupported_device_err(other)),
        }
    }
    run_discrete_gpu_host_fallback(dev, || {
        let hx = host_copy_buffer(x)?;
        let hw = weight.map(host_copy_buffer).transpose()?;
        let wv = match (weight, hw.as_ref()) {
            (Some(w), Some(buf)) => Some(rebind_view(w, buf)),
            _ => None,
        };
        cpu::fused::run_rms_norm_opt(cpu_pool(), rebind_view(x, &hx), wv, eps)
    })
}

pub(crate) fn run_cuda_or_rocm_rms_norm(
    x: TensorView<'_>,
    weight: TensorView<'_>,
    eps: f32,
) -> FireResult<StorageBuffer> {
    run_cuda_or_rocm_rms_norm_opt(x, Some(weight), eps)
}

pub(crate) fn run_cuda_or_rocm_layer_norm(
    x: TensorView<'_>,
    weight: TensorView<'_>,
    bias: TensorView<'_>,
    eps: f32,
) -> FireResult<StorageBuffer> {
    let dev = x.device();
    ensure_discrete_gpu_ready(dev)?;
    let Some(&dim) = x.shape.dims().last() else {
        return Err(FireError::ShapeMismatch(
            "LayerNorm requires input rank >= 1".into(),
        ));
    };
    if weight.shape.dims() != [dim] || bias.shape.dims() != [dim] {
        return Err(FireError::ShapeMismatch(format!(
            "LayerNorm weight {} and bias {} must match last dim [{dim}]",
            weight.shape, bias.shape
        )));
    }
    if is_discrete_gpu_native_float(x.dtype) {
        let rows = x.numel().checked_div(dim).unwrap_or(0);
        let bytes = checked_byte_len(x.numel(), x.dtype, "layer_norm")?;
        match dev {
            Device::Cuda(ord) => {
                let ctx = cuda::cuda_context_for_ordinal(ord)?;
                let (x_ref, x_off) = materialize_cuda_if_needed(&ctx, x, "layer_norm")?;
                let (w_ref, w_off) = materialize_cuda_if_needed(&ctx, weight, "layer_norm")?;
                let (b_ref, b_off) = materialize_cuda_if_needed(&ctx, bias, "layer_norm")?;
                let mut out = ctx.alloc_zeroed(bytes)?;
                ctx.launch_layer_norm(
                    x_ref.as_buf(),
                    Some(w_ref.as_buf()),
                    Some(b_ref.as_buf()),
                    &mut out,
                    None,
                    None,
                    x_off,
                    w_off,
                    b_off,
                    rows,
                    dim,
                    eps,
                    x.dtype,
                )?;
                record_cuda_op(ord);
                return Ok(StorageBuffer::Cuda(out));
            }
            Device::Rocm(ord)
                if x.is_dense_zero_offset()
                    && weight.is_dense_zero_offset()
                    && bias.is_dense_zero_offset() =>
            {
                let ctx = rocm_dispatch_context(ord)?;
                let x_buf = as_rocm_buf(x.buf, "layer_norm")?;
                let w_buf = as_rocm_buf(weight.buf, "layer_norm")?;
                let b_buf = as_rocm_buf(bias.buf, "layer_norm")?;
                let mut out = ctx.alloc_zeroed(bytes)?;
                ctx.launch_layer_norm(
                    x_buf,
                    Some(w_buf),
                    Some(b_buf),
                    &mut out,
                    None,
                    None,
                    rows,
                    dim,
                    eps,
                    x.dtype,
                )?;
                record_rocm_op(ord);
                return Ok(StorageBuffer::Rocm(out));
            }
            Device::Rocm(_) => {}
            other => return Err(unsupported_device_err(other)),
        }
    }
    run_discrete_gpu_host_fallback(dev, || {
        let hx = host_copy_buffer(x)?;
        let hw = host_copy_buffer(weight)?;
        let hb = host_copy_buffer(bias)?;
        cpu::fused::run_layer_norm(
            cpu_pool(),
            rebind_view(x, &hx),
            rebind_view(weight, &hw),
            rebind_view(bias, &hb),
            eps,
        )
    })
}

pub(crate) fn run_cuda_or_rocm_cross_entropy(
    logits: TensorView<'_>,
    targets: TensorView<'_>,
) -> FireResult<f32> {
    let dev = logits.device();
    ensure_discrete_gpu_ready(dev)?;
    if let Device::Cuda(ord) = dev {
        if is_discrete_gpu_native_float(logits.dtype) && targets.dtype == DType::I32 {
            if logits.shape.rank() == 2 && logits.shape.dims()[0] == 0 {
                return Err(FireError::InvalidArgument(
                    "cross_entropy requires non-empty logits [N, V]".into(),
                ));
            }
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let opts = CrossEntropyOpts {
                ignore_index: i64::MIN,
                reduction: crate::ReductionMode::Mean,
                label_smoothing: 0.0,
            };
            let (_shape, loss_buf) = ctx.run_cross_entropy_ext(logits, targets, opts)?;
            let raw = loss_buf.read_to_host_bytes()?;
            let val = cpu::read_float_at(&raw, logits.dtype, 0)?;
            record_cuda_op(ord);
            return Ok(val);
        }
    }
    run_discrete_gpu_host_fallback_scalar(dev, || {
        let hl = host_copy_buffer(logits)?;
        let ht = host_copy_buffer(targets)?;
        cpu::fused::run_cross_entropy(rebind_view(logits, &hl), rebind_view(targets, &ht))
    })
}

pub(crate) fn run_cuda_or_rocm_cross_entropy_backward(
    logits: TensorView<'_>,
    targets: TensorView<'_>,
    grad_loss: f32,
) -> FireResult<StorageBuffer> {
    let dev = logits.device();
    ensure_discrete_gpu_ready(dev)?;
    if let Device::Cuda(ord) = dev {
        if is_discrete_gpu_native_float(logits.dtype) && targets.dtype == DType::I32 {
            if logits.shape.rank() == 2 && logits.shape.dims()[0] == 0 {
                return Err(FireError::InvalidArgument(
                    "cross_entropy requires non-empty logits [N, V]".into(),
                ));
            }
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let scalar_shape = Shape::scalar();
            let scalar_strides = Strides::contiguous(&scalar_shape);
            let mut one_bytes = [0u8; 4];
            let elem_bytes = logits.dtype.byte_size();
            cpu::write_float_at(&mut one_bytes[..elem_bytes], logits.dtype, 0, 1.0)?;
            let go_sb = StorageBuffer::Cuda(ctx.alloc_from_bytes(&one_bytes[..elem_bytes])?);
            let go_view = TensorView {
                buf: &go_sb,
                shape: &scalar_shape,
                strides: &scalar_strides,
                offset: 0,
                dtype: logits.dtype,
            };
            let opts = CrossEntropyOpts {
                ignore_index: i64::MIN,
                reduction: crate::ReductionMode::Mean,
                label_smoothing: 0.0,
            };
            let out = ctx
                .run_cross_entropy_ext_backward_scaled(go_view, logits, targets, opts, grad_loss)?;
            record_cuda_op(ord);
            return Ok(StorageBuffer::Cuda(out));
        }
    }
    run_discrete_gpu_host_fallback(dev, || {
        let hl = host_copy_buffer(logits)?;
        let ht = host_copy_buffer(targets)?;
        cpu::fused::run_cross_entropy_backward(
            cpu_pool(),
            rebind_view(logits, &hl),
            rebind_view(targets, &ht),
            grad_loss,
        )
    })
}

pub(crate) fn run_cuda_or_rocm_sdpa(
    q: TensorView<'_>,
    k: TensorView<'_>,
    v: TensorView<'_>,
    is_causal: bool,
) -> FireResult<StorageBuffer> {
    let dev = q.device();
    ensure_discrete_gpu_ready(dev)?;
    if is_discrete_gpu_native_float(q.dtype) {
        let (_b, _h, _tq, _tk, d, _dv) = cpu::fused::validate_sdpa(&q, &k, &v)?;
        let score_mod = if is_causal {
            FlexScoreModKind::Causal
        } else {
            FlexScoreModKind::Noop
        };
        let scale = 1.0f32 / (d as f32).sqrt();
        let (out, _lse) = crate::dispatch_cuda_rocm_wave14::cuda_rocm_flex_attention_fwd(
            q,
            k,
            v,
            None,
            None,
            None,
            None,
            score_mod.as_code(),
            scale,
            0.0,
            0,
        )?;
        return Ok(out);
    }
    run_discrete_gpu_host_fallback(dev, || {
        let hq = host_copy_buffer(q)?;
        let hk = host_copy_buffer(k)?;
        let hv = host_copy_buffer(v)?;
        cpu::fused::run_sdpa(
            cpu_pool(),
            rebind_view(q, &hq),
            rebind_view(k, &hk),
            rebind_view(v, &hv),
            is_causal,
        )
    })
}

pub(crate) fn run_cuda_or_rocm_embedding(
    weight: TensorView<'_>,
    indices: TensorView<'_>,
) -> FireResult<(Shape, StorageBuffer)> {
    let dev = weight.device();
    ensure_discrete_gpu_ready(dev)?;
    if let Device::Cuda(ord) = dev {
        if is_discrete_gpu_native_float(weight.dtype)
            && matches!(indices.dtype, DType::I32 | DType::I64)
        {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let (out_shape, out) = ctx.run_embedding(weight, indices)?;
            record_cuda_op(ord);
            return Ok((out_shape, StorageBuffer::Cuda(out)));
        }
    }
    run_discrete_gpu_host_fallback_shaped(dev, || {
        let hw = host_copy_buffer(weight)?;
        let hi = host_copy_buffer(indices)?;
        cpu::fused::run_embedding(
            cpu_pool(),
            rebind_view(weight, &hw),
            rebind_view(indices, &hi),
        )
    })
}

pub(crate) fn run_cuda_or_rocm_int8_linear(
    x: TensorView<'_>,
    w_q: TensorView<'_>,
    scales: TensorView<'_>,
    bias: Option<TensorView<'_>>,
) -> FireResult<(Shape, StorageBuffer)> {
    run_discrete_gpu_host_fallback_shaped(x.device(), || {
        let hx = host_copy_buffer(x)?;
        let hw = host_copy_buffer(w_q)?;
        let hs = host_copy_buffer(scales)?;
        let hb = bias.map(host_copy_buffer).transpose()?;
        let bias_view = match (bias, hb.as_ref()) {
            (Some(bv), Some(buf)) => Some(rebind_view(bv, buf)),
            _ => None,
        };
        cpu::fused::run_int8_linear(
            cpu_pool(),
            rebind_view(x, &hx),
            rebind_view(w_q, &hw),
            rebind_view(scales, &hs),
            bias_view,
        )
    })
}

pub(crate) fn run_cuda_or_rocm_precompile_fused(
    _steps: &[FusedStep],
    _num_inputs: usize,
    device: Device,
) -> FireResult<(u64, bool)> {
    ensure_discrete_gpu_ready(device)?;
    Ok((0, true))
}

pub(crate) fn run_cuda_or_rocm_fused_pointwise(
    steps: &[FusedStep],
    inputs: &[TensorView<'_>],
    out_shape: &Shape,
    device: Device,
) -> FireResult<(StorageBuffer, u64, bool)> {
    let out = run_discrete_gpu_host_fallback(device, || {
        let host_bufs: Vec<StorageBuffer> = inputs
            .iter()
            .map(|&v| host_copy_buffer(v))
            .collect::<FireResult<Vec<_>>>()?;
        let host_views: Vec<TensorView<'_>> = inputs
            .iter()
            .zip(&host_bufs)
            .map(|(&v, b)| rebind_view(v, b))
            .collect();
        cpu::elementwise::run_fused_pointwise(cpu_pool(), steps, &host_views, out_shape)
    })?;
    Ok((out, 0, true))
}

// ============================================================================
// Extended Native Discrete GPU Dispatchers (Quant, Special, Cdist, Search, Bitwise)
// ============================================================================

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_cuda_or_rocm_int4_linear(
    x: TensorView<'_>,
    w_packed: TensorView<'_>,
    scales: TensorView<'_>,
    zeros: Option<TensorView<'_>>,
    bias: Option<TensorView<'_>>,
    out_features: usize,
    in_features: usize,
    group_size: usize,
    out_shape: &Shape,
) -> FireResult<(Shape, StorageBuffer)> {
    let dev = x.device();
    ensure_discrete_gpu_ready(dev)?;
    let m = x.numel().checked_div(in_features).unwrap_or(0);
    if is_discrete_gpu_native_float(x.dtype) {
        let out_bytes = checked_byte_len(out_shape.numel(), x.dtype, "int4_linear")?;
        match dev {
            Device::Cuda(ord)
                if x.is_contiguous()
                    && w_packed.is_contiguous()
                    && scales.is_contiguous()
                    && zeros.is_none_or(|z| z.is_contiguous())
                    && bias.is_none_or(|b| b.is_contiguous()) =>
            {
                let ctx = cuda::cuda_context_for_ordinal(ord)?;
                let x_buf = as_cuda_buf(x.buf, "int4_linear")?;
                let w_buf = as_cuda_buf(w_packed.buf, "int4_linear")?;
                let s_buf = as_cuda_buf(scales.buf, "int4_linear")?;
                let z_buf = zeros
                    .map(|z| as_cuda_buf(z.buf, "int4_linear"))
                    .transpose()?;
                let b_buf = bias
                    .map(|b| as_cuda_buf(b.buf, "int4_linear"))
                    .transpose()?;
                let mut out = ctx.alloc_zeroed(out_bytes)?;
                ctx.launch_int4_linear(
                    x_buf,
                    w_buf,
                    s_buf,
                    z_buf,
                    b_buf,
                    &mut out,
                    x.offset,
                    w_packed.offset,
                    scales.offset,
                    zeros.map_or(0, |z| z.offset),
                    bias.map_or(0, |b| b.offset),
                    m,
                    out_features,
                    in_features,
                    group_size,
                    x.dtype,
                )?;
                record_cuda_op(ord);
                return Ok((out_shape.clone(), StorageBuffer::Cuda(out)));
            }
            Device::Rocm(ord)
                if zeros.is_none()
                    && x.is_dense_zero_offset()
                    && w_packed.is_dense_zero_offset()
                    && scales.is_dense_zero_offset()
                    && bias.is_none_or(|b| b.is_dense_zero_offset()) =>
            {
                let ctx = rocm_dispatch_context(ord)?;
                let x_buf = as_rocm_buf(x.buf, "int4_linear")?;
                let w_buf = as_rocm_buf(w_packed.buf, "int4_linear")?;
                let s_buf = as_rocm_buf(scales.buf, "int4_linear")?;
                let b_buf = bias
                    .map(|b| as_rocm_buf(b.buf, "int4_linear"))
                    .transpose()?;
                let mut out = ctx.alloc_zeroed(out_bytes)?;
                ctx.launch_int4_linear(
                    x_buf,
                    w_buf,
                    s_buf,
                    None,
                    b_buf,
                    &mut out,
                    m,
                    in_features,
                    out_features,
                    group_size,
                    x.dtype,
                )?;
                record_rocm_op(ord);
                return Ok((out_shape.clone(), StorageBuffer::Rocm(out)));
            }
            Device::Cuda(_) | Device::Rocm(_) => {}
            other => return Err(unsupported_device_err(other)),
        }
    }
    run_discrete_gpu_host_fallback_shaped(dev, || {
        let hx = host_copy_buffer(x)?;
        let hw = host_copy_buffer(w_packed)?;
        let hs = host_copy_buffer(scales)?;
        let hz = zeros.map(host_copy_buffer).transpose()?;
        let hb = bias.map(host_copy_buffer).transpose()?;
        let z_view = match (zeros, hz.as_ref()) {
            (Some(zv), Some(buf)) => Some(rebind_view(zv, buf)),
            _ => None,
        };
        let b_view = match (bias, hb.as_ref()) {
            (Some(bv), Some(buf)) => Some(rebind_view(bv, buf)),
            _ => None,
        };
        cpu::quant_adv::run_int4_linear(
            cpu_pool(),
            rebind_view(x, &hx),
            rebind_view(w_packed, &hw),
            rebind_view(scales, &hs),
            z_view,
            b_view,
            out_features,
            in_features,
            group_size,
        )
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_cuda_or_rocm_nf4_linear(
    x: TensorView<'_>,
    w_packed: TensorView<'_>,
    absmax: TensorView<'_>,
    dq_scales: Option<TensorView<'_>>,
    bias: Option<TensorView<'_>>,
    out_features: usize,
    in_features: usize,
    block_size: usize,
    dq_block_size: usize,
    out_shape: &Shape,
) -> FireResult<(Shape, StorageBuffer)> {
    let dev = x.device();
    ensure_discrete_gpu_ready(dev)?;
    let m = x.numel().checked_div(in_features).unwrap_or(0);
    if is_discrete_gpu_native_float(x.dtype) {
        let out_bytes = checked_byte_len(out_shape.numel(), x.dtype, "nf4_linear")?;
        match dev {
            Device::Cuda(ord)
                if x.is_contiguous()
                    && w_packed.is_contiguous()
                    && absmax.is_contiguous()
                    && dq_scales.is_none_or(|d| d.is_contiguous())
                    && bias.is_none_or(|b| b.is_contiguous()) =>
            {
                let ctx = cuda::cuda_context_for_ordinal(ord)?;
                let x_buf = as_cuda_buf(x.buf, "nf4_linear")?;
                let w_buf = as_cuda_buf(w_packed.buf, "nf4_linear")?;
                let abs_buf = as_cuda_buf(absmax.buf, "nf4_linear")?;
                let dq_buf = dq_scales
                    .map(|d| as_cuda_buf(d.buf, "nf4_linear"))
                    .transpose()?;
                let b_buf = bias.map(|b| as_cuda_buf(b.buf, "nf4_linear")).transpose()?;
                let mut out = ctx.alloc_zeroed(out_bytes)?;
                ctx.launch_nf4_linear(
                    x_buf,
                    w_buf,
                    abs_buf,
                    dq_buf,
                    b_buf,
                    &mut out,
                    x.offset,
                    w_packed.offset,
                    absmax.offset,
                    dq_scales.map_or(0, |d| d.offset),
                    bias.map_or(0, |b| b.offset),
                    m,
                    out_features,
                    in_features,
                    block_size,
                    dq_block_size,
                    x.dtype,
                )?;
                record_cuda_op(ord);
                return Ok((out_shape.clone(), StorageBuffer::Cuda(out)));
            }
            Device::Rocm(ord)
                if dq_scales.is_none()
                    && in_features.is_multiple_of(2)
                    && block_size > 0
                    && in_features.is_multiple_of(block_size)
                    && x.is_dense_zero_offset()
                    && w_packed.is_dense_zero_offset()
                    && absmax.is_dense_zero_offset()
                    && bias.is_none_or(|b| b.is_dense_zero_offset()) =>
            {
                let ctx = rocm_dispatch_context(ord)?;
                let x_buf = as_rocm_buf(x.buf, "nf4_linear")?;
                let w_buf = as_rocm_buf(w_packed.buf, "nf4_linear")?;
                let abs_buf = as_rocm_buf(absmax.buf, "nf4_linear")?;
                let b_buf = bias.map(|b| as_rocm_buf(b.buf, "nf4_linear")).transpose()?;
                let mut out = ctx.alloc_zeroed(out_bytes)?;
                ctx.launch_nf4_linear(
                    x_buf,
                    w_buf,
                    abs_buf,
                    b_buf,
                    &mut out,
                    m,
                    in_features,
                    out_features,
                    block_size,
                    x.dtype,
                )?;
                record_rocm_op(ord);
                return Ok((out_shape.clone(), StorageBuffer::Rocm(out)));
            }
            Device::Cuda(_) | Device::Rocm(_) => {}
            other => return Err(unsupported_device_err(other)),
        }
    }
    run_discrete_gpu_host_fallback_shaped(dev, || {
        let hx = host_copy_buffer(x)?;
        let hw = host_copy_buffer(w_packed)?;
        let ha = host_copy_buffer(absmax)?;
        let hd = dq_scales.map(host_copy_buffer).transpose()?;
        let hb = bias.map(host_copy_buffer).transpose()?;
        let d_view = match (dq_scales, hd.as_ref()) {
            (Some(dv), Some(buf)) => Some(rebind_view(dv, buf)),
            _ => None,
        };
        let b_view = match (bias, hb.as_ref()) {
            (Some(bv), Some(buf)) => Some(rebind_view(bv, buf)),
            _ => None,
        };
        cpu::quant_adv::run_nf4_linear(
            cpu_pool(),
            rebind_view(x, &hx),
            rebind_view(w_packed, &hw),
            rebind_view(absmax, &ha),
            d_view,
            b_view,
            out_features,
            in_features,
            block_size,
            dq_block_size,
        )
    })
}

pub(crate) fn run_cuda_or_rocm_fake_quantize_per_tensor(
    x: TensorView<'_>,
    scale: f64,
    zero_point: i32,
    quant_min: i32,
    quant_max: i32,
) -> FireResult<StorageBuffer> {
    let dev = x.device();
    ensure_discrete_gpu_ready(dev)?;
    let scale_f32 = scale as f32;
    if is_discrete_gpu_native_float(x.dtype) && scale_f32.is_finite() && scale_f32 > 0.0 {
        let n = x.numel();
        let bytes = checked_byte_len(n, x.dtype, "fake_quantize_per_tensor")?;
        match dev {
            Device::Cuda(ord) if x.is_contiguous() => {
                let ctx = cuda::cuda_context_for_ordinal(ord)?;
                let x_buf = as_cuda_buf(x.buf, "fake_quantize_per_tensor")?;
                let mut out = ctx.alloc_zeroed(bytes)?;
                ctx.launch_fake_quantize_per_tensor(
                    x_buf, &mut out, None, x.offset, n, scale_f32, zero_point, quant_min,
                    quant_max, x.dtype,
                )?;
                record_cuda_op(ord);
                return Ok(StorageBuffer::Cuda(out));
            }
            Device::Rocm(ord) if x.is_dense_zero_offset() => {
                let ctx = rocm_dispatch_context(ord)?;
                let x_buf = as_rocm_buf(x.buf, "fake_quantize_per_tensor")?;
                let mut out = ctx.alloc_zeroed(bytes)?;
                ctx.launch_fake_quantize_per_tensor(
                    x_buf, &mut out, n, scale_f32, zero_point, quant_min, quant_max, x.dtype,
                )?;
                record_rocm_op(ord);
                return Ok(StorageBuffer::Rocm(out));
            }
            Device::Cuda(_) | Device::Rocm(_) => {}
            other => return Err(unsupported_device_err(other)),
        }
    }
    run_discrete_gpu_host_fallback(dev, || {
        let hx = host_copy_buffer(x)?;
        cpu::quant_adv::run_fake_quantize_per_tensor(
            cpu_pool(),
            rebind_view(x, &hx),
            scale,
            zero_point,
            quant_min,
            quant_max,
        )
    })
}

pub(crate) fn run_cuda_or_rocm_cdist(
    x1: TensorView<'_>,
    x2: TensorView<'_>,
    p: f64,
    spec: &cpu::comp_tensor_ops::CdistSpec,
) -> FireResult<(Shape, StorageBuffer)> {
    let dev = x1.device();
    ensure_discrete_gpu_ready(dev)?;
    let p_f32 = p as f32;
    let p_f32_valid = !p_f32.is_nan()
        && p_f32 >= 0.0
        && (p.is_infinite() == p_f32.is_infinite())
        && (p == 0.0 || p_f32 > 0.0);
    let no_batch_broadcast = spec.b1_shape == spec.out_batch && spec.b2_shape == spec.out_batch;
    if is_discrete_gpu_native_float(x1.dtype) && p_f32_valid && no_batch_broadcast {
        let out_bytes = checked_byte_len(spec.out_shape.numel(), x1.dtype, "cdist")?;
        match dev {
            Device::Cuda(ord) if x1.is_contiguous() && x2.is_contiguous() => {
                let ctx = cuda::cuda_context_for_ordinal(ord)?;
                let x1_buf = as_cuda_buf(x1.buf, "cdist")?;
                let x2_buf = as_cuda_buf(x2.buf, "cdist")?;
                let mut out = ctx.alloc_zeroed(out_bytes)?;
                ctx.launch_cdist(
                    x1_buf,
                    x2_buf,
                    &mut out,
                    x1.offset,
                    x2.offset,
                    spec.batch_numel,
                    spec.p_rows,
                    spec.r_rows,
                    spec.m_cols,
                    p_f32,
                    x1.dtype,
                )?;
                record_cuda_op(ord);
                return Ok((spec.out_shape.clone(), StorageBuffer::Cuda(out)));
            }
            Device::Rocm(ord) if x1.is_dense_zero_offset() && x2.is_dense_zero_offset() => {
                let ctx = rocm_dispatch_context(ord)?;
                let x1_buf = as_rocm_buf(x1.buf, "cdist")?;
                let x2_buf = as_rocm_buf(x2.buf, "cdist")?;
                let mut out = ctx.alloc_zeroed(out_bytes)?;
                ctx.launch_cdist(
                    x1_buf,
                    x2_buf,
                    &mut out,
                    spec.batch_numel,
                    spec.p_rows,
                    spec.r_rows,
                    spec.m_cols,
                    p_f32,
                    x1.dtype,
                )?;
                record_rocm_op(ord);
                return Ok((spec.out_shape.clone(), StorageBuffer::Rocm(out)));
            }
            Device::Cuda(_) | Device::Rocm(_) => {}
            other => return Err(unsupported_device_err(other)),
        }
    }
    run_discrete_gpu_host_fallback_shaped(dev, || {
        let h1 = host_copy_buffer(x1)?;
        let h2 = host_copy_buffer(x2)?;
        cpu::comp_tensor_ops::run_cdist(cpu_pool(), rebind_view(x1, &h1), rebind_view(x2, &h2), p)
    })
}

pub(crate) fn run_cuda_or_rocm_searchsorted(
    boundaries: TensorView<'_>,
    values: TensorView<'_>,
    right: bool,
    out_int32: bool,
    spec: &cpu::comp_tensor_ops::SearchsortedSpec,
) -> FireResult<StorageBuffer> {
    let dev = boundaries.device();
    ensure_discrete_gpu_ready(dev)?;
    if out_int32
        && boundaries.dtype == values.dtype
        && is_discrete_gpu_native_float(boundaries.dtype)
    {
        let out_bytes = checked_byte_len(values.numel(), DType::I32, "searchsorted")?;
        let sorted_rows = if spec.boundaries_is_1d {
            1
        } else {
            spec.num_rows
        };
        match dev {
            Device::Cuda(ord) if boundaries.is_contiguous() && values.is_contiguous() => {
                let ctx = cuda::cuda_context_for_ordinal(ord)?;
                let s_buf = as_cuda_buf(boundaries.buf, "searchsorted")?;
                let v_buf = as_cuda_buf(values.buf, "searchsorted")?;
                let mut out = ctx.alloc_zeroed(out_bytes)?;
                ctx.launch_searchsorted(
                    s_buf,
                    v_buf,
                    &mut out,
                    boundaries.offset,
                    values.offset,
                    spec.num_rows,
                    sorted_rows,
                    spec.seq_len,
                    spec.vals_per_row,
                    right,
                    boundaries.dtype,
                )?;
                record_cuda_op(ord);
                return Ok(StorageBuffer::Cuda(out));
            }
            Device::Rocm(ord)
                if boundaries.is_dense_zero_offset() && values.is_dense_zero_offset() =>
            {
                let ctx = rocm_dispatch_context(ord)?;
                let s_buf = as_rocm_buf(boundaries.buf, "searchsorted")?;
                let v_buf = as_rocm_buf(values.buf, "searchsorted")?;
                let mut out = ctx.alloc_zeroed(out_bytes)?;
                ctx.launch_searchsorted(
                    s_buf,
                    v_buf,
                    &mut out,
                    spec.num_rows,
                    spec.seq_len,
                    spec.vals_per_row,
                    spec.boundaries_is_1d,
                    right,
                    boundaries.dtype,
                )?;
                record_rocm_op(ord);
                return Ok(StorageBuffer::Rocm(out));
            }
            Device::Cuda(_) | Device::Rocm(_) => {}
            other => return Err(unsupported_device_err(other)),
        }
    }
    run_discrete_gpu_host_fallback(dev, || {
        let hb = host_copy_buffer(boundaries)?;
        let hv = host_copy_buffer(values)?;
        cpu::comp_tensor_ops::run_searchsorted(
            cpu_pool(),
            rebind_view(boundaries, &hb),
            rebind_view(values, &hv),
            right,
            out_int32,
        )
    })
}

pub(crate) fn run_cuda_or_rocm_special_unary(
    op: SpecialUnaryOp,
    x: TensorView<'_>,
) -> FireResult<StorageBuffer> {
    let dev = x.device();
    ensure_discrete_gpu_ready(dev)?;
    if is_discrete_gpu_native_float(x.dtype) {
        let n = x.numel();
        let bytes = checked_byte_len(n, x.dtype, "special_unary")?;
        match dev {
            Device::Cuda(ord) if x.is_contiguous() => {
                let cu_op = match op {
                    SpecialUnaryOp::Entr => Some(CudaSpecialUnaryOp::Entr),
                    SpecialUnaryOp::Expit => Some(CudaSpecialUnaryOp::Expit),
                    SpecialUnaryOp::Exp2 => Some(CudaSpecialUnaryOp::Exp2),
                    SpecialUnaryOp::Ndtr => Some(CudaSpecialUnaryOp::Ndtr),
                    SpecialUnaryOp::Sinc => Some(CudaSpecialUnaryOp::Sinc),
                    SpecialUnaryOp::I0 => Some(CudaSpecialUnaryOp::BesselI0),
                    SpecialUnaryOp::I1 => Some(CudaSpecialUnaryOp::BesselI1),
                    SpecialUnaryOp::BesselJ0 => Some(CudaSpecialUnaryOp::BesselJ0),
                    SpecialUnaryOp::BesselJ1 => Some(CudaSpecialUnaryOp::BesselJ1),
                    _ => None,
                };
                if let Some(cu_op) = cu_op {
                    let ctx = cuda::cuda_context_for_ordinal(ord)?;
                    let x_buf = as_cuda_buf(x.buf, "special_unary")?;
                    let mut out = ctx.alloc_zeroed(bytes)?;
                    ctx.launch_special_unary(x_buf, &mut out, x.offset, n, cu_op, 0.0, x.dtype)?;
                    record_cuda_op(ord);
                    return Ok(StorageBuffer::Cuda(out));
                }
            }
            Device::Rocm(ord) if x.is_dense_zero_offset() => {
                let rocm_op = match op {
                    SpecialUnaryOp::Entr => Some(RocmSpecialUnaryOp::Entr),
                    SpecialUnaryOp::Exp2 => Some(RocmSpecialUnaryOp::Exp2),
                    SpecialUnaryOp::Ndtr => Some(RocmSpecialUnaryOp::Ndtr),
                    SpecialUnaryOp::Sinc => Some(RocmSpecialUnaryOp::Sinc),
                    SpecialUnaryOp::I0 => Some(RocmSpecialUnaryOp::I0),
                    _ => None,
                };
                if let Some(rocm_op) = rocm_op {
                    let ctx = rocm_dispatch_context(ord)?;
                    let x_buf = as_rocm_buf(x.buf, "special_unary")?;
                    let mut out = ctx.alloc_zeroed(bytes)?;
                    ctx.launch_special_unary(x_buf, &mut out, n, rocm_op, x.dtype)?;
                    record_rocm_op(ord);
                    return Ok(StorageBuffer::Rocm(out));
                }
            }
            Device::Cuda(_) | Device::Rocm(_) => {}
            other => return Err(unsupported_device_err(other)),
        }
    }
    run_discrete_gpu_host_fallback(dev, || {
        let hx = host_copy_buffer(x)?;
        cpu::special_ops::run_special_unary(cpu_pool(), op, rebind_view(x, &hx))
    })
}

pub(crate) fn run_cuda_or_rocm_special_logit(
    x: TensorView<'_>,
    eps: Option<f64>,
) -> FireResult<StorageBuffer> {
    let dev = x.device();
    ensure_discrete_gpu_ready(dev)?;
    if is_discrete_gpu_native_float(x.dtype) {
        let n = x.numel();
        let bytes = checked_byte_len(n, x.dtype, "special_logit")?;
        match dev {
            Device::Cuda(ord) if x.is_contiguous() => {
                let param_opt = match eps {
                    None => Some(-1.0f32),
                    Some(e) => {
                        let e32 = e as f32;
                        (e32.is_finite() && (0.0..=0.5).contains(&e32) && (e == 0.0 || e32 > 0.0))
                            .then_some(e32)
                    }
                };
                if let Some(param) = param_opt {
                    let ctx = cuda::cuda_context_for_ordinal(ord)?;
                    let x_buf = as_cuda_buf(x.buf, "special_logit")?;
                    let mut out = ctx.alloc_zeroed(bytes)?;
                    ctx.launch_special_unary(
                        x_buf,
                        &mut out,
                        x.offset,
                        n,
                        CudaSpecialUnaryOp::Logit,
                        param,
                        x.dtype,
                    )?;
                    record_cuda_op(ord);
                    return Ok(StorageBuffer::Cuda(out));
                }
            }
            Device::Rocm(ord) if eps.is_none() && x.is_dense_zero_offset() => {
                let ctx = rocm_dispatch_context(ord)?;
                let x_buf = as_rocm_buf(x.buf, "special_logit")?;
                let mut out = ctx.alloc_zeroed(bytes)?;
                ctx.launch_special_unary(x_buf, &mut out, n, RocmSpecialUnaryOp::Logit, x.dtype)?;
                record_rocm_op(ord);
                return Ok(StorageBuffer::Rocm(out));
            }
            Device::Cuda(_) | Device::Rocm(_) => {}
            other => return Err(unsupported_device_err(other)),
        }
    }
    run_discrete_gpu_host_fallback(dev, || {
        let hx = host_copy_buffer(x)?;
        cpu::special_ops::run_special_logit(cpu_pool(), rebind_view(x, &hx), eps)
    })
}

/// Runs native broadcast elementwise `pow(a, b)` on `Device::Cuda(ord)` (`F32`/`F16`/`BF16`,
/// zero host fallback).
pub(crate) fn run_cuda_pow(
    ord: usize,
    a: TensorView<'_>,
    b: TensorView<'_>,
    out_shape: &Shape,
) -> FireResult<StorageBuffer> {
    let dev = Device::Cuda(ord);
    ensure_discrete_gpu_ready(dev)?;
    if a.dtype != b.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "run_pow_cuda dtype mismatch: {} vs {}",
            a.dtype, b.dtype
        )));
    }
    if !is_discrete_gpu_native_float(a.dtype) {
        return Err(FireError::DTypeMismatch(format!(
            "run_pow_cuda requires F32, F16, or BF16 on CUDA, got {}",
            a.dtype
        )));
    }
    let a_exp = a.strides.expand(a.shape, out_shape)?;
    let b_exp = b.strides.expand(b.shape, out_shape)?;
    let ctx = cuda::cuda_context_for_ordinal(ord)?;
    let n = out_shape.checked_numel()?;
    let bytes = checked_byte_len(n, a.dtype, "run_pow_cuda")?;
    if n == 0 {
        let out = ctx.alloc_zeroed(0)?;
        record_cuda_op(ord);
        return Ok(StorageBuffer::Cuda(out));
    }
    let (a_ref, a_off) = materialize_cuda_expanded(&ctx, a, out_shape, &a_exp, "run_pow_cuda")?;
    let (b_ref, b_off) = materialize_cuda_expanded(&ctx, b, out_shape, &b_exp, "run_pow_cuda")?;
    let mut out = ctx.alloc_zeroed(bytes)?;
    ctx.launch_special_binary(
        a_ref.as_buf(),
        b_ref.as_buf(),
        &mut out,
        a_off,
        b_off,
        n,
        CudaSpecialBinaryOp::Pow,
        a.dtype,
    )?;
    record_cuda_op(ord);
    Ok(StorageBuffer::Cuda(out))
}

/// Attempts a native discrete GPU `launch_special_binary` for dense same-shape `F32`/`F16`/`BF16`.
/// Returns `Ok(Some(buf))` on native execution, `Ok(None)` when caller should fall back to CPU.
pub(crate) fn try_cuda_or_rocm_special_binary(
    cu_op: Option<CudaSpecialBinaryOp>,
    rocm_op: Option<RocmSpecialBinaryOp>,
    a: TensorView<'_>,
    b: TensorView<'_>,
    out_shape: &Shape,
) -> FireResult<Option<StorageBuffer>> {
    let dev = a.device();
    ensure_discrete_gpu_ready(dev)?;
    if a.shape != out_shape || b.shape != out_shape || !is_discrete_gpu_native_float(a.dtype) {
        return Ok(None);
    }
    let n = out_shape.numel();
    let bytes = checked_byte_len(n, a.dtype, "special_binary")?;
    match dev {
        Device::Cuda(ord) if a.is_contiguous() && b.is_contiguous() => {
            if let Some(op) = cu_op {
                let ctx = cuda::cuda_context_for_ordinal(ord)?;
                let a_buf = as_cuda_buf(a.buf, "special_binary")?;
                let b_buf = as_cuda_buf(b.buf, "special_binary")?;
                let mut out = ctx.alloc_zeroed(bytes)?;
                ctx.launch_special_binary(
                    a_buf, b_buf, &mut out, a.offset, b.offset, n, op, a.dtype,
                )?;
                record_cuda_op(ord);
                return Ok(Some(StorageBuffer::Cuda(out)));
            }
            Ok(None)
        }
        Device::Rocm(ord) if a.is_dense_zero_offset() && b.is_dense_zero_offset() => {
            if let Some(op) = rocm_op {
                let ctx = rocm_dispatch_context(ord)?;
                let a_buf = as_rocm_buf(a.buf, "special_binary")?;
                let b_buf = as_rocm_buf(b.buf, "special_binary")?;
                let mut out = ctx.alloc_zeroed(bytes)?;
                ctx.launch_special_binary(a_buf, b_buf, &mut out, n, op, a.dtype)?;
                record_rocm_op(ord);
                return Ok(Some(StorageBuffer::Rocm(out)));
            }
            Ok(None)
        }
        Device::Cuda(_) | Device::Rocm(_) => Ok(None),
        other => Err(unsupported_device_err(other)),
    }
}

pub(crate) fn run_cuda_or_rocm_special_binary(
    op: SpecialBinaryOp,
    a: TensorView<'_>,
    b: TensorView<'_>,
    out_shape: &Shape,
) -> FireResult<StorageBuffer> {
    let (cu_op, rocm_op) = match op {
        SpecialBinaryOp::Xlogy => (
            Some(CudaSpecialBinaryOp::Xlogy),
            Some(RocmSpecialBinaryOp::Xlogy),
        ),
        SpecialBinaryOp::Xlog1py => (
            Some(CudaSpecialBinaryOp::Xlog1py),
            Some(RocmSpecialBinaryOp::Xlog1py),
        ),
        SpecialBinaryOp::Gammainc | SpecialBinaryOp::Gammaincc | SpecialBinaryOp::Zeta => {
            (None, None)
        }
    };
    if let Some(out) = try_cuda_or_rocm_special_binary(cu_op, rocm_op, a, b, out_shape)? {
        return Ok(out);
    }
    run_discrete_gpu_host_fallback(a.device(), || {
        let ha = host_copy_buffer(a)?;
        let hb = host_copy_buffer(b)?;
        cpu::special_ops::run_special_binary(
            cpu_pool(),
            op,
            rebind_view(a, &ha),
            rebind_view(b, &hb),
            out_shape,
        )
    })
}

pub(crate) fn run_cuda_or_rocm_comp_float_binary(
    op: CompFloatBinaryOp,
    a: TensorView<'_>,
    b: TensorView<'_>,
    out_shape: &Shape,
) -> FireResult<(Shape, StorageBuffer)> {
    let (cu_op, rocm_op) = match op {
        CompFloatBinaryOp::Hypot => (
            Some(CudaSpecialBinaryOp::Hypot),
            Some(RocmSpecialBinaryOp::Hypot),
        ),
        CompFloatBinaryOp::Copysign => (
            Some(CudaSpecialBinaryOp::Copysign),
            Some(RocmSpecialBinaryOp::Copysign),
        ),
        CompFloatBinaryOp::Nextafter | CompFloatBinaryOp::Heaviside => (None, None),
    };
    if let Some(out) = try_cuda_or_rocm_special_binary(cu_op, rocm_op, a, b, out_shape)? {
        return Ok((out_shape.clone(), out));
    }
    run_discrete_gpu_host_fallback_shaped(a.device(), || {
        let ha = host_copy_buffer(a)?;
        let hb = host_copy_buffer(b)?;
        cpu::comp_tensor_ops::run_comp_float_binary(
            cpu_pool(),
            op,
            rebind_view(a, &ha),
            rebind_view(b, &hb),
        )
    })
}

pub(crate) fn run_cuda_or_rocm_comp_int_binary(
    op: CompIntBinaryOp,
    a: TensorView<'_>,
    b: TensorView<'_>,
    out_shape: &Shape,
) -> FireResult<(Shape, StorageBuffer)> {
    let dev = a.device();
    ensure_discrete_gpu_ready(dev)?;
    if a.shape == out_shape && b.shape == out_shape {
        let n = out_shape.numel();
        let bytes = checked_byte_len(n, a.dtype, "comp_int_binary")?;
        match dev {
            Device::Cuda(ord) if a.is_contiguous() && b.is_contiguous() && a.dtype == b.dtype => {
                let cu_op = match op {
                    CompIntBinaryOp::BitwiseAnd => Some(CudaBitwiseOp::And),
                    CompIntBinaryOp::BitwiseOr => Some(CudaBitwiseOp::Or),
                    CompIntBinaryOp::BitwiseXor => Some(CudaBitwiseOp::Xor),
                    CompIntBinaryOp::BitwiseLeftShift => Some(CudaBitwiseOp::LeftShift),
                    CompIntBinaryOp::BitwiseRightShift => Some(CudaBitwiseOp::RightShift),
                    CompIntBinaryOp::Gcd | CompIntBinaryOp::Lcm => None,
                };
                let dtype_ok = match op {
                    CompIntBinaryOp::BitwiseAnd
                    | CompIntBinaryOp::BitwiseOr
                    | CompIntBinaryOp::BitwiseXor => {
                        is_discrete_gpu_wave13_int(a.dtype) || a.dtype == DType::Bool
                    }
                    CompIntBinaryOp::BitwiseLeftShift | CompIntBinaryOp::BitwiseRightShift => {
                        is_discrete_gpu_wave13_int(a.dtype)
                    }
                    CompIntBinaryOp::Gcd | CompIntBinaryOp::Lcm => false,
                };
                if let (Some(cu_op), true) = (cu_op, dtype_ok) {
                    let ctx = cuda::cuda_context_for_ordinal(ord)?;
                    let a_buf = as_cuda_buf(a.buf, "comp_int_binary")?;
                    let b_buf = as_cuda_buf(b.buf, "comp_int_binary")?;
                    let mut out = ctx.alloc_zeroed(bytes)?;
                    ctx.launch_bitwise_int(
                        a_buf,
                        Some(b_buf),
                        &mut out,
                        a.offset,
                        b.offset,
                        n,
                        cu_op,
                        a.dtype,
                    )?;
                    record_cuda_op(ord);
                    return Ok((out_shape.clone(), StorageBuffer::Cuda(out)));
                }
            }
            Device::Rocm(ord) if a.dtype == b.dtype => {
                let rocm_op = match op {
                    CompIntBinaryOp::BitwiseAnd => Some(RocmBitwiseOp::And),
                    CompIntBinaryOp::BitwiseOr => Some(RocmBitwiseOp::Or),
                    CompIntBinaryOp::BitwiseXor => Some(RocmBitwiseOp::Xor),
                    CompIntBinaryOp::BitwiseLeftShift => Some(RocmBitwiseOp::LeftShift),
                    CompIntBinaryOp::BitwiseRightShift => Some(RocmBitwiseOp::RightShift),
                    CompIntBinaryOp::Gcd | CompIntBinaryOp::Lcm => None,
                };
                let dtype_ok = match op {
                    CompIntBinaryOp::BitwiseAnd
                    | CompIntBinaryOp::BitwiseOr
                    | CompIntBinaryOp::BitwiseXor => {
                        is_discrete_gpu_wave13_int(a.dtype) || a.dtype == DType::Bool
                    }
                    CompIntBinaryOp::BitwiseLeftShift | CompIntBinaryOp::BitwiseRightShift => {
                        is_discrete_gpu_wave13_int(a.dtype)
                    }
                    CompIntBinaryOp::Gcd | CompIntBinaryOp::Lcm => false,
                };
                if let (Some(rocm_op), true) = (rocm_op, dtype_ok) {
                    let ctx = rocm_dispatch_context(ord)?;
                    let a_owned = (!a.is_dense_zero_offset())
                        .then(|| ctx.run_contiguous_copy(a))
                        .transpose()?;
                    let b_owned = (!b.is_dense_zero_offset())
                        .then(|| ctx.run_contiguous_copy(b))
                        .transpose()?;
                    let a_buf = match a_owned.as_ref() {
                        Some(buf) => buf,
                        None => as_rocm_buf(a.buf, "comp_int_binary")?,
                    };
                    let b_buf = match b_owned.as_ref() {
                        Some(buf) => buf,
                        None => as_rocm_buf(b.buf, "comp_int_binary")?,
                    };
                    let mut out = ctx.alloc_zeroed(bytes)?;
                    ctx.launch_bitwise_int(a_buf, Some(b_buf), &mut out, n, rocm_op, a.dtype)?;
                    record_rocm_op(ord);
                    return Ok((out_shape.clone(), StorageBuffer::Rocm(out)));
                }
            }
            Device::Cuda(_) | Device::Rocm(_) => {}
            other => return Err(unsupported_device_err(other)),
        }
    }
    run_discrete_gpu_host_fallback_shaped(dev, || {
        let ha = host_copy_buffer(a)?;
        let hb = host_copy_buffer(b)?;
        cpu::comp_tensor_ops::run_comp_int_binary(
            cpu_pool(),
            op,
            rebind_view(a, &ha),
            rebind_view(b, &hb),
        )
    })
}

pub(crate) fn run_cuda_or_rocm_bitwise_not(a: TensorView<'_>) -> FireResult<StorageBuffer> {
    let dev = a.device();
    ensure_discrete_gpu_ready(dev)?;
    let n = a.numel();
    let bytes = checked_byte_len(n, a.dtype, "bitwise_not")?;
    match dev {
        Device::Cuda(ord)
            if a.is_contiguous()
                && (is_discrete_gpu_wave13_int(a.dtype) || a.dtype == DType::Bool) =>
        {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let a_buf = as_cuda_buf(a.buf, "bitwise_not")?;
            let mut out = ctx.alloc_zeroed(bytes)?;
            ctx.launch_bitwise_int(
                a_buf,
                None,
                &mut out,
                a.offset,
                0,
                n,
                CudaBitwiseOp::Not,
                a.dtype,
            )?;
            record_cuda_op(ord);
            return Ok(StorageBuffer::Cuda(out));
        }
        Device::Rocm(ord) if is_discrete_gpu_wave13_int(a.dtype) || a.dtype == DType::Bool => {
            let ctx = rocm_dispatch_context(ord)?;
            let a_owned = (!a.is_dense_zero_offset())
                .then(|| ctx.run_contiguous_copy(a))
                .transpose()?;
            let a_buf = match a_owned.as_ref() {
                Some(buf) => buf,
                None => as_rocm_buf(a.buf, "bitwise_not")?,
            };
            let mut out = ctx.alloc_zeroed(bytes)?;
            ctx.launch_bitwise_int(a_buf, None, &mut out, n, RocmBitwiseOp::Not, a.dtype)?;
            record_rocm_op(ord);
            return Ok(StorageBuffer::Rocm(out));
        }
        Device::Cuda(_) | Device::Rocm(_) => {}
        other => return Err(unsupported_device_err(other)),
    }
    run_discrete_gpu_host_fallback(dev, || {
        let ha = host_copy_buffer(a)?;
        cpu::comp_tensor_ops::run_bitwise_not(cpu_pool(), rebind_view(a, &ha))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda::ops_dispatch::{new_mock_cuda_context, MockCudaContextGuard};
    use crate::rocm::ops_dispatch::{new_mock_rocm_context, MockRocmContextGuard};
    use crate::{execution_stats, run_binary, run_matmul, run_reduce, run_softmax, run_unary};
    use fire_types::Strides;

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn read_f32s(buf: &StorageBuffer) -> Vec<f32> {
        buf.copy_to_host_bytes()
            .expect("d2h")
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect()
    }

    #[test]
    fn mock_cuda_f32_trailing_l2_norm_avoids_full_size_temporary() -> FireResult<()> {
        let ord = 884;
        let dev = Device::Cuda(ord);
        let ctx = new_mock_cuda_context(ord)?;
        let _guard = MockCudaContextGuard::install(ord, ctx.clone());
        let shape = Shape::new(&[3, 64, 96]);
        let strides = Strides::contiguous(&shape);
        let offset = 64 * 96;
        let values: Vec<f32> = (0..shape.numel() + offset)
            .map(|i| ((i % 317) as f32 - 158.0) / 159.0)
            .collect();
        let buf = upload_to_discrete_gpu(dev, &f32_bytes(&values))?;
        let view = TensorView {
            buf: &buf,
            shape: &shape,
            strides: &strides,
            offset,
            dtype: DType::F32,
        };

        // Exercise the block-per-row kernel and the two-stage batch-of-matrices kernel.
        for axes in [&[2][..], &[1, 2][..]] {
            ctx.reset_peak_memory();
            let active = ctx.memory_stats().active_bytes;
            let (out_shape, actual) = run_cuda_lp_norm(ord, view, 2.0, axes, true)?;
            assert!(
                ctx.memory_stats().peak_active_bytes - active < shape.numel() * 4,
                "norm should avoid a full-sized temporary for {axes:?}"
            );
            let squares = upload_to_discrete_gpu(
                dev,
                &f32_bytes(&values[offset..].iter().map(|x| x * x).collect::<Vec<_>>()),
            )?;
            let (ref_shape, sums) = run_cuda_reduce_dims(
                ord,
                ReduceOp::Sum,
                TensorView {
                    buf: &squares,
                    offset: 0,
                    ..view
                },
                axes,
                true,
            )?;
            let reference = read_f32s(&sums)
                .into_iter()
                .map(f32::sqrt)
                .collect::<Vec<_>>();
            assert_eq!(out_shape, ref_shape);
            assert_eq!(
                actual.copy_to_host_bytes()?,
                f32_bytes(&reference),
                "{axes:?}"
            );
        }
        Ok(())
    }

    fn assert_cuda_f32_strided_l2_norm(ord: usize) -> FireResult<()> {
        let ctx = cuda::cuda_context_for_ordinal(ord)?;
        let dev = Device::Cuda(ord);
        // Cover the serial cutoff, narrow columns, both tile tails, and uneven stride-256 loops.
        for (axis, inner) in [
            (63, 19),
            (64, 89),
            (159, 7),
            (159, 89),
            (257, 91),
            (768, 96),
        ] {
            let shape = Shape::new(&[3, axis, inner]);
            let strides = Strides::contiguous(&shape);
            let offset = 3;
            let values: Vec<f32> = (0..shape.numel() + offset)
                .map(|i| {
                    let shift = (i % 23) as i32 - 12;
                    ((i % 317) as f32 - 158.0) * 2.0f32.powi(shift)
                })
                .collect();
            let buf = upload_to_discrete_gpu(dev, &f32_bytes(&values))?;
            let view = TensorView {
                buf: &buf,
                shape: &shape,
                strides: &strides,
                offset,
                dtype: DType::F32,
            };
            for keepdim in [false, true] {
                ctx.reset_peak_memory();
                let active = ctx.memory_stats().active_bytes;
                let (actual_shape, actual) = crate::run_lp_norm(view, 2.0, &[1], keepdim)?;
                assert!(
                    ctx.memory_stats().peak_active_bytes - active < shape.numel() * 4,
                    "norm should avoid a full-sized temporary for {shape}"
                );

                let squares = run_unary(UnaryOp::Square, view)?;
                let (expected_shape, sums) = run_cuda_reduce_dims(
                    ord,
                    ReduceOp::Sum,
                    TensorView {
                        buf: &squares,
                        offset: 0,
                        ..view
                    },
                    &[1],
                    keepdim,
                )?;
                let expected_strides = Strides::contiguous(&expected_shape);
                let expected = run_unary(
                    UnaryOp::Sqrt,
                    TensorView {
                        buf: &sums,
                        shape: &expected_shape,
                        strides: &expected_strides,
                        offset: 0,
                        dtype: DType::F32,
                    },
                )?;
                assert_eq!(actual_shape, expected_shape);
                assert_eq!(
                    actual.copy_to_host_bytes()?,
                    expected.copy_to_host_bytes()?,
                    "{shape}, keepdim={keepdim}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn mock_cuda_f32_strided_l2_norm_avoids_full_size_temporary() -> FireResult<()> {
        let ord = 885;
        let _guard = MockCudaContextGuard::install(ord, new_mock_cuda_context(ord)?);
        assert_cuda_f32_strided_l2_norm(ord)
    }

    #[test]
    #[ignore = "requires a CUDA device and NVRTC"]
    fn cuda_f32_strided_l2_norm_matches_separate_square_and_sum() -> FireResult<()> {
        assert_cuda_f32_strided_l2_norm(0)
    }

    #[test]
    fn unavailable_discrete_gpu_returns_err_without_fallback() {
        assert!(matches!(
            ensure_discrete_gpu_ready(Device::Cuda(usize::MAX)),
            Err(FireError::BackendUnavailable(_))
        ));
        assert!(matches!(
            ensure_discrete_gpu_ready(Device::Rocm(usize::MAX)),
            Err(FireError::BackendUnavailable(_))
        ));
        assert!(matches!(
            run_cuda_or_rocm_precompile_fused(&[], 0, Device::Cuda(usize::MAX)),
            Err(FireError::BackendUnavailable(_))
        ));
        assert!(matches!(
            run_cuda_or_rocm_precompile_fused(&[], 0, Device::Rocm(usize::MAX)),
            Err(FireError::BackendUnavailable(_))
        ));
    }

    #[test]
    fn mock_cuda_and_rocm_core_ops_dispatch_natively_without_fallback() {
        let cuda_ord = 778usize;
        let rocm_ord = 779usize;
        let cuda_ctx = new_mock_cuda_context(cuda_ord).expect("mock cuda");
        let rocm_ctx = new_mock_rocm_context(rocm_ord).expect("mock rocm");
        let _cuda_guard = MockCudaContextGuard::install(cuda_ord, cuda_ctx);
        let _rocm_guard = MockRocmContextGuard::install(rocm_ord, rocm_ctx);

        let before = execution_stats();
        for dev in [Device::Cuda(cuda_ord), Device::Rocm(rocm_ord)] {
            let s22 = Shape::new(&[2, 2]);
            let st22 = Strides::contiguous(&s22);
            let a_buf = upload_to_discrete_gpu(dev, &f32_bytes(&[1.0, -2.0, 3.0, 4.0])).expect("a");
            let b_buf = upload_to_discrete_gpu(dev, &f32_bytes(&[5.0, 6.0, 7.0, 8.0])).expect("b");
            let a = TensorView {
                buf: &a_buf,
                shape: &s22,
                strides: &st22,
                offset: 0,
                dtype: DType::F32,
            };
            let b = TensorView {
                buf: &b_buf,
                shape: &s22,
                strides: &st22,
                offset: 0,
                dtype: DType::F32,
            };

            let u = run_unary(UnaryOp::Relu, a).expect("unary relu");
            assert_eq!(u.device(), dev);
            assert_eq!(read_f32s(&u), vec![1.0, 0.0, 3.0, 4.0]);

            let add = run_binary(BinaryOp::Add, a, b, &s22).expect("binary add");
            assert_eq!(add.device(), dev);
            assert_eq!(read_f32s(&add), vec![6.0, 4.0, 10.0, 12.0]);

            let (mm_shape, mm) = run_matmul(a, b).expect("matmul");
            assert_eq!(mm_shape, s22);
            assert_eq!(mm.device(), dev);
            assert_eq!(read_f32s(&mm), vec![-9.0, -10.0, 43.0, 50.0]);

            let (r_shape, red) = run_reduce(ReduceOp::Sum, b, 1, false).expect("reduce sum");
            assert_eq!(r_shape, Shape::new(&[2]));
            assert_eq!(read_f32s(&red), vec![11.0, 15.0]);

            let sm = run_softmax(b, 1, false).expect("softmax");
            let sm_vals = read_f32s(&sm);
            assert!((sm_vals[0] + sm_vals[1] - 1.0).abs() < 1e-5);
            assert!((sm_vals[2] + sm_vals[3] - 1.0).abs() < 1e-5);
        }

        let after = execution_stats();
        assert!(after.cuda_ops >= before.cuda_ops + 5);
        assert!(after.rocm_ops >= before.rocm_ops + 5);
        assert_eq!(
            after.cpu_fallback_ops, before.cpu_fallback_ops,
            "Discrete-GPU core op routing must incur zero CPU fallbacks"
        );
    }

    #[test]
    fn mock_cuda_and_rocm_wave13_i16_and_strided_materialize_zero_fallback() {
        let cuda_ord = 780usize;
        let rocm_ord = 781usize;
        let _cuda_guard = MockCudaContextGuard::install(
            cuda_ord,
            new_mock_cuda_context(cuda_ord).expect("mock cuda"),
        );
        let _rocm_guard = MockRocmContextGuard::install(
            rocm_ord,
            new_mock_rocm_context(rocm_ord).expect("mock rocm"),
        );

        let i16_bytes =
            |vals: &[i16]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let read_i16s = |buf: &StorageBuffer| -> Vec<i16> {
            let bytes = buf.copy_to_host_bytes().expect("d2h");
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .copied()
                .map(i16::from_le_bytes)
                .collect()
        };

        let before = execution_stats();
        for dev in [Device::Cuda(cuda_ord), Device::Rocm(rocm_ord)] {
            let s22 = Shape::new(&[2, 2]);
            let st22 = Strides::contiguous(&s22);
            let a_buf = upload_to_discrete_gpu(dev, &i16_bytes(&[-3, 4, -5, 6])).expect("a");
            let b_buf = upload_to_discrete_gpu(dev, &i16_bytes(&[10, 2, 3, -1])).expect("b");
            let a = TensorView {
                buf: &a_buf,
                shape: &s22,
                strides: &st22,
                offset: 0,
                dtype: DType::I16,
            };
            let b = TensorView {
                buf: &b_buf,
                shape: &s22,
                strides: &st22,
                offset: 0,
                dtype: DType::I16,
            };

            let neg = run_unary(UnaryOp::Neg, a).expect("i16 neg");
            assert_eq!(read_i16s(&neg), vec![3, -4, 5, -6]);

            let add = run_binary(BinaryOp::Add, a, b, &s22).expect("i16 add");
            assert_eq!(read_i16s(&add), vec![7, 6, -2, 5]);

            let (rsh, sum) = run_reduce(ReduceOp::Sum, b, 1, false).expect("i16 sum");
            assert_eq!(rsh, Shape::new(&[2]));
            assert_eq!(read_i16s(&sum), vec![12, 2]);

            let (_, band) =
                run_cuda_or_rocm_comp_int_binary(CompIntBinaryOp::BitwiseAnd, a, b, &s22)
                    .expect("i16 bitwise_and");
            assert_eq!(read_i16s(&band), vec![-3 & 10, 4 & 2, -5 & 3, 6]);

            let bnot = run_cuda_or_rocm_bitwise_not(b).expect("i16 bitwise_not");
            assert_eq!(read_i16s(&bnot), vec![!10i16, !2i16, !3i16, !-1i16]);

            // Transposed strided materialize_contiguous (2x2 with strides [1, 2])
            let st_t = Strides::new(&[1, 2]);
            let transposed = TensorView {
                buf: &b_buf,
                shape: &s22,
                strides: &st_t,
                offset: 0,
                dtype: DType::I16,
            };
            let mat = run_cuda_or_rocm_materialize(transposed).expect("strided materialize");
            assert_eq!(read_i16s(&mat), vec![10, 3, 2, -1]);
        }

        let after = execution_stats();
        assert_eq!(
            after.cpu_fallback_ops, before.cpu_fallback_ops,
            "Wave 13 I16 & strided materialize routing must incur zero CPU fallbacks"
        );
    }

    #[test]
    fn mock_cuda_nanochat_w3_zero_fallback_and_parity() {
        use crate::{
            run_addmm, run_apply_rope_backward_cuda, run_apply_rope_cuda, run_axpy_strided_cuda,
            run_cat, run_clamp, run_clamp_backward, run_copy_into_strided_cuda,
            run_count_valid_targets, run_cross_entropy, run_cross_entropy_backward,
            run_cross_entropy_ext, run_cross_entropy_ext_backward_scaled, run_embedding,
            run_embedding_backward, run_fill_pattern_strided_cuda, run_fill_strided_cuda,
            run_layer_norm, run_lerp_scalar, run_lerp_tensor, run_lp_norm, run_matmul_nd,
            run_outer, run_pow_cuda, run_reduce_dims, run_rms_norm_backward, run_rms_norm_opt,
            run_sdpa, run_sdpa_ext, run_sdpa_ext_backward, run_unary_backward,
            run_unary_backward_hp, CrossEntropyOpts, ReductionMode, SdpaOpts,
        };

        let ord = 883usize;
        let dev = Device::Cuda(ord);
        let _guard =
            MockCudaContextGuard::install(ord, new_mock_cuda_context(ord).expect("mock cuda 883"));

        let f16_bytes = |vals: &[f32]| -> Vec<u8> {
            let mut out = vec![0u8; vals.len() * 2];
            for (i, &v) in vals.iter().enumerate() {
                cpu::write_float_at(&mut out, DType::F16, i, v).expect("write f16");
            }
            out
        };
        let read_f16s = |buf: &StorageBuffer| -> Vec<f32> {
            let raw = buf.copy_to_host_bytes().expect("d2h f16");
            (0..raw.len() / 2)
                .map(|i| cpu::read_float_at(&raw, DType::F16, i).expect("read f16"))
                .collect()
        };
        let i32_bytes =
            |vals: &[i32]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let i64_bytes =
            |vals: &[i64]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let upload_f32 = |vals: &[f32]| -> StorageBuffer {
            upload_to_discrete_gpu(dev, &f32_bytes(vals)).expect("upload f32")
        };
        let cpu_f32 = |vals: &[f32]| -> StorageBuffer {
            StorageBuffer::from_bytes(Device::Cpu, &f32_bytes(vals)).expect("cpu f32")
        };
        let assert_close = |actual: &[f32], expected: &[f32], tol: f32, label: &str| {
            assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
            for (idx, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
                assert!(
                    (a - e).abs() <= tol || (a.is_nan() && e.is_nan()),
                    "{label}[{idx}]: got {a}, expected {e} (tol={tol})"
                );
            }
        };

        let before = execution_stats();

        // 1. Universal CUDA matmul_nd (1D, 2D+T, ND@2D, 3D+mT, 4D broadcast, F16, empty)
        {
            // 1D @ 1D
            let s4 = Shape::new(&[4]);
            let st4 = Strides::contiguous(&s4);
            let a_g = upload_f32(&[1.0, 2.0, 3.0, 4.0]);
            let b_g = upload_f32(&[2.0, -1.0, 0.5, 3.0]);
            let (sh, out) = run_matmul_nd(
                TensorView {
                    buf: &a_g,
                    shape: &s4,
                    strides: &st4,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &b_g,
                    shape: &s4,
                    strides: &st4,
                    offset: 0,
                    dtype: DType::F32,
                },
            )
            .expect("1d@1d");
            assert_eq!(sh, Shape::scalar());
            assert_close(&read_f32s(&out), &[13.5], 1e-5, "1d@1d");

            // 2D @ 2D.T (zero-copy NT)
            let s23 = Shape::new(&[2, 3]);
            let st23 = Strides::contiguous(&s23);
            let s32 = Shape::new(&[3, 2]);
            let st_t = Strides::new(&[1, 3]); // [2, 3] raw transposed to [3, 2]
            let m1_g = upload_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
            let m2_g = upload_f32(&[2.0, -1.0, 0.5, 1.0, 3.0, -2.0]);
            let m1_c = cpu_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
            let m2_c = cpu_f32(&[2.0, -1.0, 0.5, 1.0, 3.0, -2.0]);
            let (sh_g, out_g) = run_matmul_nd(
                TensorView {
                    buf: &m1_g,
                    shape: &s23,
                    strides: &st23,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &m2_g,
                    shape: &s32,
                    strides: &st_t,
                    offset: 0,
                    dtype: DType::F32,
                },
            )
            .expect("2d@2d.T gpu");
            let (sh_c, out_c) = run_matmul_nd(
                TensorView {
                    buf: &m1_c,
                    shape: &s23,
                    strides: &st23,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &m2_c,
                    shape: &s32,
                    strides: &st_t,
                    offset: 0,
                    dtype: DType::F32,
                },
            )
            .expect("2d@2d.T cpu");
            assert_eq!(sh_g, sh_c);
            assert_close(&read_f32s(&out_g), &read_f32s(&out_c), 1e-5, "2d@2d.T");

            // Flattened N-D @ 2D.T: [2, 2, 3] @ [3, 2] (transposed)
            let s223 = Shape::new(&[2, 2, 3]);
            let st223 = Strides::contiguous(&s223);
            let nd_vals: Vec<f32> = (1..=12).map(|v| v as f32 * 0.5).collect();
            let nd_g = upload_f32(&nd_vals);
            let nd_c = cpu_f32(&nd_vals);
            let (sh_g, out_g) = run_matmul_nd(
                TensorView {
                    buf: &nd_g,
                    shape: &s223,
                    strides: &st223,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &m2_g,
                    shape: &s32,
                    strides: &st_t,
                    offset: 0,
                    dtype: DType::F32,
                },
            )
            .expect("nd@2d.T gpu");
            let (sh_c, out_c) = run_matmul_nd(
                TensorView {
                    buf: &nd_c,
                    shape: &s223,
                    strides: &st223,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &m2_c,
                    shape: &s32,
                    strides: &st_t,
                    offset: 0,
                    dtype: DType::F32,
                },
            )
            .expect("nd@2d.T cpu");
            assert_eq!(sh_g, sh_c);
            assert_close(&read_f32s(&out_g), &read_f32s(&out_c), 1e-4, "nd@2d.T");

            // 3D @ 3D.mT (Muon-style batched NT): [2, 2, 3] @ [2, 3, 2] where B is [2, 2, 3].mT
            let s232 = Shape::new(&[2, 3, 2]);
            let st_mt = Strides::new(&[6, 1, 3]);
            let (sh_g, out_g) = run_matmul_nd(
                TensorView {
                    buf: &nd_g,
                    shape: &s223,
                    strides: &st223,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &nd_g,
                    shape: &s232,
                    strides: &st_mt,
                    offset: 0,
                    dtype: DType::F32,
                },
            )
            .expect("3d@3d.mT gpu");
            let (sh_c, out_c) = run_matmul_nd(
                TensorView {
                    buf: &nd_c,
                    shape: &s223,
                    strides: &st223,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &nd_c,
                    shape: &s232,
                    strides: &st_mt,
                    offset: 0,
                    dtype: DType::F32,
                },
            )
            .expect("3d@3d.mT cpu");
            assert_eq!(sh_g, sh_c);
            assert_close(&read_f32s(&out_g), &read_f32s(&out_c), 1e-4, "3d@3d.mT");

            // 4D @ 4D with batch broadcasting: [2, 3, 2, 3] @ [2, 1, 3, 2]
            let s4a = Shape::new(&[2, 3, 2, 3]);
            let st4a = Strides::contiguous(&s4a);
            let s4b = Shape::new(&[2, 1, 3, 2]);
            let st4b = Strides::contiguous(&s4b);
            let a4_vals: Vec<f32> = (0..36).map(|i| ((i % 7) as f32 - 3.0) * 0.25).collect();
            let b4_vals: Vec<f32> = (0..12).map(|i| ((i % 5) as f32 - 2.0) * 0.5).collect();
            let a4_g = upload_f32(&a4_vals);
            let b4_g = upload_f32(&b4_vals);
            let a4_c = cpu_f32(&a4_vals);
            let b4_c = cpu_f32(&b4_vals);
            let (sh_g, out_g) = run_matmul_nd(
                TensorView {
                    buf: &a4_g,
                    shape: &s4a,
                    strides: &st4a,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &b4_g,
                    shape: &s4b,
                    strides: &st4b,
                    offset: 0,
                    dtype: DType::F32,
                },
            )
            .expect("4d broadcast gpu");
            let (sh_c, out_c) = run_matmul_nd(
                TensorView {
                    buf: &a4_c,
                    shape: &s4a,
                    strides: &st4a,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &b4_c,
                    shape: &s4b,
                    strides: &st4b,
                    offset: 0,
                    dtype: DType::F32,
                },
            )
            .expect("4d broadcast cpu");
            assert_eq!(sh_g, sh_c);
            assert_close(&read_f32s(&out_g), &read_f32s(&out_c), 1e-4, "4d broadcast");

            // F16 2D @ 2D.T
            let f16_a = upload_to_discrete_gpu(dev, &f16_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
                .expect("f16 a");
            let f16_b = upload_to_discrete_gpu(dev, &f16_bytes(&[2.0, -1.0, 0.5, 1.0, 3.0, -2.0]))
                .expect("f16 b");
            let (sh_h, out_h) = run_matmul_nd(
                TensorView {
                    buf: &f16_a,
                    shape: &s23,
                    strides: &st23,
                    offset: 0,
                    dtype: DType::F16,
                },
                TensorView {
                    buf: &f16_b,
                    shape: &s32,
                    strides: &st_t,
                    offset: 0,
                    dtype: DType::F16,
                },
            )
            .expect("f16 2d@2d.T");
            assert_eq!(sh_h, Shape::new(&[2, 2]));
            assert_close(
                &read_f16s(&out_h),
                &[1.5, 1.0, 6.0, 7.0],
                2e-2,
                "f16 2d@2d.T",
            );

            // addmm (broadcast 1D bias + beta=0 NaN guard) & outer
            let s2 = Shape::new(&[2]);
            let st2 = Strides::contiguous(&s2);
            let bias_g = upload_f32(&[10.0, -4.0]);
            let bias_c = cpu_f32(&[10.0, -4.0]);
            let (sh_g, out_g) = run_addmm(
                TensorView {
                    buf: &bias_g,
                    shape: &s2,
                    strides: &st2,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &m1_g,
                    shape: &s23,
                    strides: &st23,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &m2_g,
                    shape: &s32,
                    strides: &st_t,
                    offset: 0,
                    dtype: DType::F32,
                },
                0.5,
                2.0,
            )
            .expect("addmm gpu");
            let (sh_c, out_c) = run_addmm(
                TensorView {
                    buf: &bias_c,
                    shape: &s2,
                    strides: &st2,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &m1_c,
                    shape: &s23,
                    strides: &st23,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &m2_c,
                    shape: &s32,
                    strides: &st_t,
                    offset: 0,
                    dtype: DType::F32,
                },
                0.5,
                2.0,
            )
            .expect("addmm cpu");
            assert_eq!(sh_g, sh_c);
            assert_close(&read_f32s(&out_g), &read_f32s(&out_c), 1e-4, "addmm");

            let nan_bias = upload_f32(&[f32::NAN, f32::INFINITY]);
            let (_, out_b0) = run_addmm(
                TensorView {
                    buf: &nan_bias,
                    shape: &s2,
                    strides: &st2,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &m1_g,
                    shape: &s23,
                    strides: &st23,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &m2_g,
                    shape: &s32,
                    strides: &st_t,
                    offset: 0,
                    dtype: DType::F32,
                },
                0.0,
                1.0,
            )
            .expect("addmm beta=0");
            assert_close(
                &read_f32s(&out_b0),
                &[1.5, 1.0, 6.0, 7.0],
                1e-4,
                "addmm beta=0",
            );

            let s3 = Shape::new(&[3]);
            let st3 = Strides::contiguous(&s3);
            let oa_g = upload_f32(&[1.0, -2.0, 3.0]);
            let ob_g = upload_f32(&[4.0, 5.0]);
            let (sh_o, out_o) = run_outer(
                TensorView {
                    buf: &oa_g,
                    shape: &s3,
                    strides: &st3,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &ob_g,
                    shape: &s2,
                    strides: &st2,
                    offset: 0,
                    dtype: DType::F32,
                },
            )
            .expect("outer");
            assert_eq!(sh_o, Shape::new(&[3, 2]));
            assert_close(
                &read_f32s(&out_o),
                &[4.0, 5.0, -8.0, -10.0, 12.0, 15.0],
                1e-5,
                "outer",
            );
        }

        // 2. SDPA (`run_sdpa`, `run_sdpa_ext`, `run_sdpa_ext_backward`: causal, GQA, sliding window)
        {
            let sq = Shape::new(&[1, 4, 4, 4]);
            let stq = Strides::contiguous(&sq);
            let skv = Shape::new(&[1, 2, 4, 4]);
            let stkv = Strides::contiguous(&skv);
            let slse = Shape::new(&[1, 4, 4]);
            let stlse = Strides::contiguous(&slse);
            let q_vals: Vec<f32> = (0..64)
                .map(|i| ((i * 7 % 11) as f32 - 5.0) * 0.15)
                .collect();
            let k_vals: Vec<f32> = (0..32)
                .map(|i| ((i * 5 % 13) as f32 - 6.0) * 0.15)
                .collect();
            let v_vals: Vec<f32> = (0..32).map(|i| ((i * 3 % 9) as f32 - 4.0) * 0.2).collect();
            let go_vals: Vec<f32> = (0..64).map(|i| ((i * 11 % 7) as f32 - 3.0) * 0.1).collect();

            let q_g = upload_f32(&q_vals);
            let k_g = upload_f32(&k_vals);
            let v_g = upload_f32(&v_vals);
            let go_g = upload_f32(&go_vals);
            let q_c = cpu_f32(&q_vals);
            let k_c = cpu_f32(&k_vals);
            let v_c = cpu_f32(&v_vals);
            let go_c = cpu_f32(&go_vals);

            // Non-ext run_sdpa (same heads: [1, 2, 4, 4])
            let sdpa_g = run_sdpa(
                TensorView {
                    buf: &k_g,
                    shape: &skv,
                    strides: &stkv,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &k_g,
                    shape: &skv,
                    strides: &stkv,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &v_g,
                    shape: &skv,
                    strides: &stkv,
                    offset: 0,
                    dtype: DType::F32,
                },
                true,
            )
            .expect("sdpa gpu");
            let sdpa_c = run_sdpa(
                TensorView {
                    buf: &k_c,
                    shape: &skv,
                    strides: &stkv,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &k_c,
                    shape: &skv,
                    strides: &stkv,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &v_c,
                    shape: &skv,
                    strides: &stkv,
                    offset: 0,
                    dtype: DType::F32,
                },
                true,
            )
            .expect("sdpa cpu");
            assert_close(&read_f32s(&sdpa_g), &read_f32s(&sdpa_c), 1e-4, "sdpa");

            for opts in [
                SdpaOpts {
                    is_causal: true,
                    enable_gqa: true,
                    window_size: None,
                    scale: None,
                },
                SdpaOpts {
                    is_causal: true,
                    enable_gqa: true,
                    window_size: Some(2),
                    scale: Some(0.4),
                },
            ] {
                let (out_g, lse_g) = run_sdpa_ext(
                    TensorView {
                        buf: &q_g,
                        shape: &sq,
                        strides: &stq,
                        offset: 0,
                        dtype: DType::F32,
                    },
                    TensorView {
                        buf: &k_g,
                        shape: &skv,
                        strides: &stkv,
                        offset: 0,
                        dtype: DType::F32,
                    },
                    TensorView {
                        buf: &v_g,
                        shape: &skv,
                        strides: &stkv,
                        offset: 0,
                        dtype: DType::F32,
                    },
                    opts,
                )
                .expect("sdpa_ext gpu");
                let (out_c, lse_c) = run_sdpa_ext(
                    TensorView {
                        buf: &q_c,
                        shape: &sq,
                        strides: &stq,
                        offset: 0,
                        dtype: DType::F32,
                    },
                    TensorView {
                        buf: &k_c,
                        shape: &skv,
                        strides: &stkv,
                        offset: 0,
                        dtype: DType::F32,
                    },
                    TensorView {
                        buf: &v_c,
                        shape: &skv,
                        strides: &stkv,
                        offset: 0,
                        dtype: DType::F32,
                    },
                    opts,
                )
                .expect("sdpa_ext cpu");
                assert_close(&read_f32s(&out_g), &read_f32s(&out_c), 1e-4, "sdpa_ext out");
                assert_close(&read_f32s(&lse_g), &read_f32s(&lse_c), 1e-4, "sdpa_ext lse");

                let (dq_g, dk_g, dv_g) = run_sdpa_ext_backward(
                    TensorView {
                        buf: &go_g,
                        shape: &sq,
                        strides: &stq,
                        offset: 0,
                        dtype: DType::F32,
                    },
                    TensorView {
                        buf: &q_g,
                        shape: &sq,
                        strides: &stq,
                        offset: 0,
                        dtype: DType::F32,
                    },
                    TensorView {
                        buf: &k_g,
                        shape: &skv,
                        strides: &stkv,
                        offset: 0,
                        dtype: DType::F32,
                    },
                    TensorView {
                        buf: &v_g,
                        shape: &skv,
                        strides: &stkv,
                        offset: 0,
                        dtype: DType::F32,
                    },
                    TensorView {
                        buf: &out_g,
                        shape: &sq,
                        strides: &stq,
                        offset: 0,
                        dtype: DType::F32,
                    },
                    TensorView {
                        buf: &lse_g,
                        shape: &slse,
                        strides: &stlse,
                        offset: 0,
                        dtype: DType::F32,
                    },
                    opts,
                )
                .expect("sdpa_ext_bwd gpu");
                let (dq_c, dk_c, dv_c) = run_sdpa_ext_backward(
                    TensorView {
                        buf: &go_c,
                        shape: &sq,
                        strides: &stq,
                        offset: 0,
                        dtype: DType::F32,
                    },
                    TensorView {
                        buf: &q_c,
                        shape: &sq,
                        strides: &stq,
                        offset: 0,
                        dtype: DType::F32,
                    },
                    TensorView {
                        buf: &k_c,
                        shape: &skv,
                        strides: &stkv,
                        offset: 0,
                        dtype: DType::F32,
                    },
                    TensorView {
                        buf: &v_c,
                        shape: &skv,
                        strides: &stkv,
                        offset: 0,
                        dtype: DType::F32,
                    },
                    TensorView {
                        buf: &out_c,
                        shape: &sq,
                        strides: &stq,
                        offset: 0,
                        dtype: DType::F32,
                    },
                    TensorView {
                        buf: &lse_c,
                        shape: &slse,
                        strides: &stlse,
                        offset: 0,
                        dtype: DType::F32,
                    },
                    opts,
                )
                .expect("sdpa_ext_bwd cpu");
                assert_close(
                    &read_f32s(&dq_g),
                    &read_f32s(&dq_c),
                    1e-4,
                    "sdpa_ext_bwd dq",
                );
                assert_close(
                    &read_f32s(&dk_g),
                    &read_f32s(&dk_c),
                    1e-4,
                    "sdpa_ext_bwd dk",
                );
                assert_close(
                    &read_f32s(&dv_g),
                    &read_f32s(&dv_c),
                    1e-4,
                    "sdpa_ext_bwd dv",
                );
            }
        }

        // 3. Broadcast binary, strided unary/reduce/softmax/norm, clamp, reduce_dims, lp_norm, lerp
        {
            let sa = Shape::new(&[2, 1, 3]);
            let sta = Strides::contiguous(&sa);
            let sb = Shape::new(&[1, 2, 3]);
            let stb = Strides::contiguous(&sb);
            let so = Shape::new(&[2, 2, 3]);
            let sto = Strides::contiguous(&so);
            let a_g = upload_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
            let b_g = upload_f32(&[10.0, 20.0, 30.0, -1.0, -2.0, -3.0]);
            let a_c = cpu_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
            let b_c = cpu_f32(&[10.0, 20.0, 30.0, -1.0, -2.0, -3.0]);

            let bin_g = run_binary(
                BinaryOp::Add,
                TensorView {
                    buf: &a_g,
                    shape: &sa,
                    strides: &sta,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &b_g,
                    shape: &sb,
                    strides: &stb,
                    offset: 0,
                    dtype: DType::F32,
                },
                &so,
            )
            .expect("bcast binary gpu");
            let bin_c = run_binary(
                BinaryOp::Add,
                TensorView {
                    buf: &a_c,
                    shape: &sa,
                    strides: &sta,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &b_c,
                    shape: &sb,
                    strides: &stb,
                    offset: 0,
                    dtype: DType::F32,
                },
                &so,
            )
            .expect("bcast binary cpu");
            assert_close(&read_f32s(&bin_g), &read_f32s(&bin_c), 1e-5, "bcast binary");

            // Strided (transposed [3, 2]) unary, reduce, softmax, rms_norm, layer_norm
            let s32 = Shape::new(&[3, 2]);
            let st_t = Strides::new(&[1, 3]);
            let s2 = Shape::new(&[2]);
            let st2 = Strides::contiguous(&s2);
            let w_g = upload_f32(&[1.2, 0.8]);
            let bi_g = upload_f32(&[0.1, -0.2]);
            let w_c = cpu_f32(&[1.2, 0.8]);
            let bi_c = cpu_f32(&[0.1, -0.2]);
            let vt_g = TensorView {
                buf: &a_g,
                shape: &s32,
                strides: &st_t,
                offset: 0,
                dtype: DType::F32,
            };
            let vt_c = TensorView {
                buf: &a_c,
                shape: &s32,
                strides: &st_t,
                offset: 0,
                dtype: DType::F32,
            };

            assert_close(
                &read_f32s(&run_unary(UnaryOp::Silu, vt_g).expect("strided unary gpu")),
                &read_f32s(&run_unary(UnaryOp::Silu, vt_c).expect("strided unary cpu")),
                1e-5,
                "strided unary",
            );
            assert_close(
                &read_f32s(
                    &run_reduce(ReduceOp::Mean, vt_g, 1, false)
                        .expect("strided red gpu")
                        .1,
                ),
                &read_f32s(
                    &run_reduce(ReduceOp::Mean, vt_c, 1, false)
                        .expect("strided red cpu")
                        .1,
                ),
                1e-5,
                "strided reduce",
            );
            assert_close(
                &read_f32s(&run_softmax(vt_g, 1, true).expect("strided log_softmax gpu")),
                &read_f32s(&run_softmax(vt_c, 1, true).expect("strided log_softmax cpu")),
                1e-5,
                "strided log_softmax",
            );
            let rms_g = run_rms_norm_opt(
                vt_g,
                Some(TensorView {
                    buf: &w_g,
                    shape: &s2,
                    strides: &st2,
                    offset: 0,
                    dtype: DType::F32,
                }),
                1e-5,
            )
            .expect("strided rms gpu");
            let rms_c = run_rms_norm_opt(
                vt_c,
                Some(TensorView {
                    buf: &w_c,
                    shape: &s2,
                    strides: &st2,
                    offset: 0,
                    dtype: DType::F32,
                }),
                1e-5,
            )
            .expect("strided rms cpu");
            assert_close(
                &read_f32s(&rms_g),
                &read_f32s(&rms_c),
                1e-4,
                "strided rms_norm",
            );

            let ln_g = run_layer_norm(
                vt_g,
                TensorView {
                    buf: &w_g,
                    shape: &s2,
                    strides: &st2,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &bi_g,
                    shape: &s2,
                    strides: &st2,
                    offset: 0,
                    dtype: DType::F32,
                },
                1e-5,
            )
            .expect("strided ln gpu");
            let ln_c = run_layer_norm(
                vt_c,
                TensorView {
                    buf: &w_c,
                    shape: &s2,
                    strides: &st2,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &bi_c,
                    shape: &s2,
                    strides: &st2,
                    offset: 0,
                    dtype: DType::F32,
                },
                1e-5,
            )
            .expect("strided ln cpu");
            assert_close(
                &read_f32s(&ln_g),
                &read_f32s(&ln_c),
                1e-4,
                "strided layer_norm",
            );

            // clamp & clamp_backward
            let go6_g = upload_f32(&[0.5, 1.5, -2.0, 3.0, -1.0, 2.5]);
            let go6_c = cpu_f32(&[0.5, 1.5, -2.0, 3.0, -1.0, 2.5]);
            assert_close(
                &read_f32s(&run_clamp(vt_g, Some(2.0), Some(5.0)).expect("clamp gpu")),
                &read_f32s(&run_clamp(vt_c, Some(2.0), Some(5.0)).expect("clamp cpu")),
                1e-5,
                "clamp",
            );
            assert_close(
                &read_f32s(
                    &run_clamp_backward(
                        TensorView {
                            buf: &go6_g,
                            shape: &s32,
                            strides: &Strides::contiguous(&s32),
                            offset: 0,
                            dtype: DType::F32,
                        },
                        vt_g,
                        Some(2.0),
                        Some(5.0),
                    )
                    .expect("clamp_bwd gpu"),
                ),
                &read_f32s(
                    &run_clamp_backward(
                        TensorView {
                            buf: &go6_c,
                            shape: &s32,
                            strides: &Strides::contiguous(&s32),
                            offset: 0,
                            dtype: DType::F32,
                        },
                        vt_c,
                        Some(2.0),
                        Some(5.0),
                    )
                    .expect("clamp_bwd cpu"),
                ),
                1e-5,
                "clamp_backward",
            );

            // reduce_dims (multi-axis + global, including Var) & lp_norm (L2, L1, +inf, -inf)
            let v12_g = TensorView {
                buf: &bin_g,
                shape: &so,
                strides: &sto,
                offset: 0,
                dtype: DType::F32,
            };
            let v12_c = TensorView {
                buf: &bin_c,
                shape: &so,
                strides: &sto,
                offset: 0,
                dtype: DType::F32,
            };
            for op in [ReduceOp::Sum, ReduceOp::Mean, ReduceOp::Max, ReduceOp::Var] {
                let (sh_g, r_g) =
                    run_reduce_dims(op, v12_g, &[0, 2], true).expect("reduce_dims gpu");
                let (sh_c, r_c) =
                    run_reduce_dims(op, v12_c, &[0, 2], true).expect("reduce_dims cpu");
                assert_eq!(sh_g, sh_c);
                assert_close(
                    &read_f32s(&r_g),
                    &read_f32s(&r_c),
                    1e-4,
                    "reduce_dims multi",
                );

                let (sh_g, r_g) =
                    run_reduce_dims(op, v12_g, &[], false).expect("reduce_dims all gpu");
                let (sh_c, r_c) =
                    run_reduce_dims(op, v12_c, &[], false).expect("reduce_dims all cpu");
                assert_eq!(sh_g, sh_c);
                assert_close(&read_f32s(&r_g), &read_f32s(&r_c), 1e-3, "reduce_dims all");
            }
            for lp_ord in [2.0, 1.0, f64::INFINITY, f64::NEG_INFINITY] {
                let (sh_g, n_g) = run_lp_norm(v12_g, lp_ord, &[0, 2], false).expect("lp_norm gpu");
                let (sh_c, n_c) = run_lp_norm(v12_c, lp_ord, &[0, 2], false).expect("lp_norm cpu");
                assert_eq!(sh_g, sh_c);
                assert_close(&read_f32s(&n_g), &read_f32s(&n_c), 1e-4, "lp_norm");
            }

            // lerp_scalar & lerp_tensor (broadcasted)
            let w3_g = upload_f32(&[0.25, 0.5, 0.75]);
            let w3_c = cpu_f32(&[0.25, 0.5, 0.75]);
            let s113 = Shape::new(&[1, 1, 3]);
            let st113 = Strides::contiguous(&s113);
            let ls_g = run_lerp_scalar(
                TensorView {
                    buf: &a_g,
                    shape: &sa,
                    strides: &sta,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &b_g,
                    shape: &sb,
                    strides: &stb,
                    offset: 0,
                    dtype: DType::F32,
                },
                0.3,
            )
            .expect("lerp_scalar gpu");
            let ls_c = run_lerp_scalar(
                TensorView {
                    buf: &a_c,
                    shape: &sa,
                    strides: &sta,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &b_c,
                    shape: &sb,
                    strides: &stb,
                    offset: 0,
                    dtype: DType::F32,
                },
                0.3,
            )
            .expect("lerp_scalar cpu");
            assert_close(&read_f32s(&ls_g), &read_f32s(&ls_c), 1e-4, "lerp_scalar");

            let lt_g = run_lerp_tensor(
                TensorView {
                    buf: &a_g,
                    shape: &sa,
                    strides: &sta,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &b_g,
                    shape: &sb,
                    strides: &stb,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &w3_g,
                    shape: &s113,
                    strides: &st113,
                    offset: 0,
                    dtype: DType::F32,
                },
            )
            .expect("lerp_tensor gpu");
            let lt_c = run_lerp_tensor(
                TensorView {
                    buf: &a_c,
                    shape: &sa,
                    strides: &sta,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &b_c,
                    shape: &sb,
                    strides: &stb,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &w3_c,
                    shape: &s113,
                    strides: &st113,
                    offset: 0,
                    dtype: DType::F32,
                },
            )
            .expect("lerp_tensor cpu");
            assert_close(&read_f32s(&lt_g), &read_f32s(&lt_c), 1e-4, "lerp_tensor");
        }

        // 4. Cross-entropy (core + ext + backward_scaled + count_valid_targets), rms_norm_bwd,
        //    unary_bwd, unary_bwd_hp, embedding (+ bwd), cat
        {
            let s34 = Shape::new(&[3, 4]);
            let st34 = Strides::contiguous(&s34);
            let s3 = Shape::new(&[3]);
            let st3 = Strides::contiguous(&s3);
            let ssc = Shape::scalar();
            let stsc = Strides::contiguous(&ssc);
            let logits_vals = [
                1.0, 2.0, -0.5, 0.3, -1.2, 0.4, 2.5, 0.0, 0.2, -0.8, 0.9, 1.7,
            ];
            let l_g = upload_f32(&logits_vals);
            let l_c = cpu_f32(&logits_vals);
            let t32_g = upload_to_discrete_gpu(dev, &i32_bytes(&[1, 2, 3])).expect("t32 gpu");
            let t32_c =
                StorageBuffer::from_bytes(Device::Cpu, &i32_bytes(&[1, 2, 3])).expect("t32 cpu");
            let t64_g = upload_to_discrete_gpu(dev, &i64_bytes(&[1, -100, 3])).expect("t64 gpu");
            let t64_c =
                StorageBuffer::from_bytes(Device::Cpu, &i64_bytes(&[1, -100, 3])).expect("t64 cpu");

            let ce_g = run_cross_entropy(
                TensorView {
                    buf: &l_g,
                    shape: &s34,
                    strides: &st34,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &t32_g,
                    shape: &s3,
                    strides: &st3,
                    offset: 0,
                    dtype: DType::I32,
                },
            )
            .expect("ce gpu");
            let ce_c = run_cross_entropy(
                TensorView {
                    buf: &l_c,
                    shape: &s34,
                    strides: &st34,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &t32_c,
                    shape: &s3,
                    strides: &st3,
                    offset: 0,
                    dtype: DType::I32,
                },
            )
            .expect("ce cpu");
            assert!((ce_g - ce_c).abs() < 1e-4, "ce: {ce_g} vs {ce_c}");

            let ceb_g = run_cross_entropy_backward(
                TensorView {
                    buf: &l_g,
                    shape: &s34,
                    strides: &st34,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &t32_g,
                    shape: &s3,
                    strides: &st3,
                    offset: 0,
                    dtype: DType::I32,
                },
                0.75,
            )
            .expect("ce_bwd gpu");
            let ceb_c = run_cross_entropy_backward(
                TensorView {
                    buf: &l_c,
                    shape: &s34,
                    strides: &st34,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &t32_c,
                    shape: &s3,
                    strides: &st3,
                    offset: 0,
                    dtype: DType::I32,
                },
                0.75,
            )
            .expect("ce_bwd cpu");
            assert_close(&read_f32s(&ceb_g), &read_f32s(&ceb_c), 1e-4, "ce_bwd");

            let ce_opts = CrossEntropyOpts {
                ignore_index: -100,
                reduction: ReductionMode::Mean,
                label_smoothing: 0.1,
            };
            let (_, cee_g) = run_cross_entropy_ext(
                TensorView {
                    buf: &l_g,
                    shape: &s34,
                    strides: &st34,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &t64_g,
                    shape: &s3,
                    strides: &st3,
                    offset: 0,
                    dtype: DType::I64,
                },
                ce_opts,
            )
            .expect("ce_ext gpu");
            let (_, cee_c) = run_cross_entropy_ext(
                TensorView {
                    buf: &l_c,
                    shape: &s34,
                    strides: &st34,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &t64_c,
                    shape: &s3,
                    strides: &st3,
                    offset: 0,
                    dtype: DType::I64,
                },
                ce_opts,
            )
            .expect("ce_ext cpu");
            assert_close(&read_f32s(&cee_g), &read_f32s(&cee_c), 1e-4, "ce_ext");

            let go1_g = upload_f32(&[1.5]);
            let go1_c = cpu_f32(&[1.5]);
            let ceeb_g = run_cross_entropy_ext_backward_scaled(
                TensorView {
                    buf: &go1_g,
                    shape: &ssc,
                    strides: &stsc,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &l_g,
                    shape: &s34,
                    strides: &st34,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &t64_g,
                    shape: &s3,
                    strides: &st3,
                    offset: 0,
                    dtype: DType::I64,
                },
                ce_opts,
                0.25,
            )
            .expect("ce_ext_bwd gpu");
            let ceeb_c = run_cross_entropy_ext_backward_scaled(
                TensorView {
                    buf: &go1_c,
                    shape: &ssc,
                    strides: &stsc,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &l_c,
                    shape: &s34,
                    strides: &st34,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &t64_c,
                    shape: &s3,
                    strides: &st3,
                    offset: 0,
                    dtype: DType::I64,
                },
                ce_opts,
                0.25,
            )
            .expect("ce_ext_bwd cpu");
            assert_close(&read_f32s(&ceeb_g), &read_f32s(&ceeb_c), 1e-4, "ce_ext_bwd");

            let valid = run_count_valid_targets(
                TensorView {
                    buf: &t64_g,
                    shape: &s3,
                    strides: &st3,
                    offset: 0,
                    dtype: DType::I64,
                },
                -100,
            )
            .expect("count_valid_targets");
            assert_eq!(valid, 2);

            // rms_norm_backward
            let s4 = Shape::new(&[4]);
            let st4 = Strides::contiguous(&s4);
            let rw_g = upload_f32(&[1.0, 0.5, 1.5, 2.0]);
            let rw_c = cpu_f32(&[1.0, 0.5, 1.5, 2.0]);
            let rgo_vals: Vec<f32> = (0..12).map(|i| (i as f32 - 5.0) * 0.2).collect();
            let rgo_g = upload_f32(&rgo_vals);
            let rgo_c = cpu_f32(&rgo_vals);
            let (gx_g, gw_g) = run_rms_norm_backward(
                TensorView {
                    buf: &rgo_g,
                    shape: &s34,
                    strides: &st34,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &l_g,
                    shape: &s34,
                    strides: &st34,
                    offset: 0,
                    dtype: DType::F32,
                },
                Some(TensorView {
                    buf: &rw_g,
                    shape: &s4,
                    strides: &st4,
                    offset: 0,
                    dtype: DType::F32,
                }),
                1e-5,
            )
            .expect("rms_bwd gpu");
            let (gx_c, gw_c) = run_rms_norm_backward(
                TensorView {
                    buf: &rgo_c,
                    shape: &s34,
                    strides: &st34,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &l_c,
                    shape: &s34,
                    strides: &st34,
                    offset: 0,
                    dtype: DType::F32,
                },
                Some(TensorView {
                    buf: &rw_c,
                    shape: &s4,
                    strides: &st4,
                    offset: 0,
                    dtype: DType::F32,
                }),
                1e-5,
            )
            .expect("rms_bwd cpu");
            assert_close(&read_f32s(&gx_g), &read_f32s(&gx_c), 1e-4, "rms_bwd gx");
            assert_close(
                &read_f32s(gw_g.as_ref().expect("gw gpu")),
                &read_f32s(gw_c.as_ref().expect("gw cpu")),
                1e-4,
                "rms_bwd gw",
            );

            // unary_backward & unary_backward_hp
            let ub_g = run_unary_backward(
                UnaryOp::Gelu,
                TensorView {
                    buf: &rgo_g,
                    shape: &s34,
                    strides: &st34,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &l_g,
                    shape: &s34,
                    strides: &st34,
                    offset: 0,
                    dtype: DType::F32,
                },
            )
            .expect("unary_bwd gpu");
            let ub_c = run_unary_backward(
                UnaryOp::Gelu,
                TensorView {
                    buf: &rgo_c,
                    shape: &s34,
                    strides: &st34,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &l_c,
                    shape: &s34,
                    strides: &st34,
                    offset: 0,
                    dtype: DType::F32,
                },
            )
            .expect("unary_bwd cpu");
            assert_close(&read_f32s(&ub_g), &read_f32s(&ub_c), 1e-4, "unary_bwd gelu");

            let ubhp_g = run_unary_backward_hp(
                UnaryOp::Erf,
                TensorView {
                    buf: &rgo_g,
                    shape: &s34,
                    strides: &st34,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &l_g,
                    shape: &s34,
                    strides: &st34,
                    offset: 0,
                    dtype: DType::F32,
                },
            )
            .expect("unary_bwd_hp gpu");
            let ubhp_c = run_unary_backward_hp(
                UnaryOp::Erf,
                TensorView {
                    buf: &rgo_c,
                    shape: &s34,
                    strides: &st34,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &l_c,
                    shape: &s34,
                    strides: &st34,
                    offset: 0,
                    dtype: DType::F32,
                },
            )
            .expect("unary_bwd_hp cpu");
            assert_close(
                &read_f32s(&ubhp_g),
                &read_f32s(&ubhp_c),
                1e-4,
                "unary_bwd_hp erf",
            );

            // embedding & embedding_backward (duplicate index 1)
            let emb_idx_g =
                upload_to_discrete_gpu(dev, &i32_bytes(&[1, 0, 1])).expect("emb idx gpu");
            let emb_idx_c = StorageBuffer::from_bytes(Device::Cpu, &i32_bytes(&[1, 0, 1]))
                .expect("emb idx cpu");
            let (esh_g, emb_g) = run_embedding(
                TensorView {
                    buf: &l_g,
                    shape: &s34,
                    strides: &st34,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &emb_idx_g,
                    shape: &s3,
                    strides: &st3,
                    offset: 0,
                    dtype: DType::I32,
                },
            )
            .expect("emb gpu");
            let (esh_c, emb_c) = run_embedding(
                TensorView {
                    buf: &l_c,
                    shape: &s34,
                    strides: &st34,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &emb_idx_c,
                    shape: &s3,
                    strides: &st3,
                    offset: 0,
                    dtype: DType::I32,
                },
            )
            .expect("emb cpu");
            assert_eq!(esh_g, esh_c);
            assert_close(&read_f32s(&emb_g), &read_f32s(&emb_c), 1e-5, "embedding");

            let eb_g = run_embedding_backward(
                TensorView {
                    buf: &rgo_g,
                    shape: &s34,
                    strides: &st34,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &emb_idx_g,
                    shape: &s3,
                    strides: &st3,
                    offset: 0,
                    dtype: DType::I32,
                },
                3,
                4,
            )
            .expect("emb_bwd gpu");
            let eb_c = run_embedding_backward(
                TensorView {
                    buf: &rgo_c,
                    shape: &s34,
                    strides: &st34,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &emb_idx_c,
                    shape: &s3,
                    strides: &st3,
                    offset: 0,
                    dtype: DType::I32,
                },
                3,
                4,
            )
            .expect("emb_bwd cpu");
            assert_close(
                &read_f32s(&eb_g),
                &read_f32s(&eb_c),
                1e-5,
                "embedding_backward",
            );

            // cat (dense + transposed view)
            let s22 = Shape::new(&[2, 2]);
            let st22 = Strides::contiguous(&s22);
            let st22_t = Strides::new(&[1, 2]);
            let c1_g = upload_f32(&[1.0, 2.0, 3.0, 4.0]);
            let c2_g = upload_f32(&[5.0, 6.0, 7.0, 8.0]);
            let c1_c = cpu_f32(&[1.0, 2.0, 3.0, 4.0]);
            let c2_c = cpu_f32(&[5.0, 6.0, 7.0, 8.0]);
            let (csh_g, cat_g) = run_cat(
                &[
                    TensorView {
                        buf: &c1_g,
                        shape: &s22,
                        strides: &st22,
                        offset: 0,
                        dtype: DType::F32,
                    },
                    TensorView {
                        buf: &c2_g,
                        shape: &s22,
                        strides: &st22_t,
                        offset: 0,
                        dtype: DType::F32,
                    },
                ],
                1,
            )
            .expect("cat gpu");
            let (csh_c, cat_c) = run_cat(
                &[
                    TensorView {
                        buf: &c1_c,
                        shape: &s22,
                        strides: &st22,
                        offset: 0,
                        dtype: DType::F32,
                    },
                    TensorView {
                        buf: &c2_c,
                        shape: &s22,
                        strides: &st22_t,
                        offset: 0,
                        dtype: DType::F32,
                    },
                ],
                1,
            )
            .expect("cat cpu");
            assert_eq!(csh_g, csh_c);
            assert_close(&read_f32s(&cat_g), &read_f32s(&cat_c), 1e-5, "cat");
        }

        // 5. Exported CUDA helpers: RoPE fwd/bwd, fill/fill_pattern/copy_into/axpy strided, pow
        {
            let sr = Shape::new(&[1, 2, 3, 4]);
            let str_r = Strides::contiguous(&sr);
            let r_vals: Vec<f32> = (0..24).map(|i| (i as f32 - 10.0) * 0.25).collect();
            let r_g = upload_f32(&r_vals);
            let rope_fwd = run_apply_rope_cuda(
                TensorView {
                    buf: &r_g,
                    shape: &sr,
                    strides: &str_r,
                    offset: 0,
                    dtype: DType::F32,
                },
                10_000.0,
                5,
            )
            .expect("rope fwd");
            let rope_inv = run_apply_rope_backward_cuda(
                TensorView {
                    buf: &rope_fwd,
                    shape: &sr,
                    strides: &str_r,
                    offset: 0,
                    dtype: DType::F32,
                },
                10_000.0,
                5,
            )
            .expect("rope bwd");
            assert_close(
                &read_f32s(&rope_inv),
                &r_vals,
                1e-4,
                "rope orthogonal roundtrip",
            );

            let s23 = Shape::new(&[2, 3]);
            let mut dst = upload_f32(&[0.0; 6]);
            let col_sh = Shape::new(&[2, 1]);
            let col_st = Strides::new(&[3, 1]);
            run_fill_strided_cuda(&mut dst, &col_sh, &col_st, 1, DType::F32, 7.5)
                .expect("fill_strided");
            assert_close(
                &read_f32s(&dst),
                &[0.0, 7.5, 0.0, 0.0, 7.5, 0.0],
                1e-6,
                "fill_strided",
            );

            let mut pat = [0u8; 16];
            pat[..4].copy_from_slice(&(-3.25f32).to_le_bytes());
            run_fill_pattern_strided_cuda(&mut dst, &col_sh, &col_st, 2, pat, 4)
                .expect("fill_pattern");
            assert_close(
                &read_f32s(&dst),
                &[0.0, 7.5, -3.25, 0.0, 7.5, -3.25],
                1e-6,
                "fill_pattern",
            );

            let src_col = upload_f32(&[11.0, 22.0]);
            run_copy_into_strided_cuda(&mut dst, &col_sh, &col_st, 0, DType::F32, &src_col)
                .expect("copy_into_strided");
            assert_close(
                &read_f32s(&dst),
                &[11.0, 7.5, -3.25, 22.0, 7.5, -3.25],
                1e-6,
                "copy_into_strided",
            );

            let rhs = upload_f32(&[1.0, 2.0, 3.0]);
            let s3 = Shape::new(&[3]);
            let st3 = Strides::contiguous(&s3);
            run_axpy_strided_cuda(
                &mut dst,
                &s23,
                &Strides::contiguous(&s23),
                0,
                DType::F32,
                TensorView {
                    buf: &rhs,
                    shape: &s3,
                    strides: &st3,
                    offset: 0,
                    dtype: DType::F32,
                },
                2.0,
            )
            .expect("axpy_strided");
            assert_close(
                &read_f32s(&dst),
                &[13.0, 11.5, 2.75, 24.0, 11.5, 2.75],
                1e-5,
                "axpy_strided",
            );

            let pa = upload_f32(&[2.0, 3.0]);
            let pb = upload_f32(&[1.0, 2.0, 3.0]);
            let s21 = Shape::new(&[2, 1]);
            let s13 = Shape::new(&[1, 3]);
            let pow_out = run_pow_cuda(
                TensorView {
                    buf: &pa,
                    shape: &s21,
                    strides: &Strides::contiguous(&s21),
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &pb,
                    shape: &s13,
                    strides: &Strides::contiguous(&s13),
                    offset: 0,
                    dtype: DType::F32,
                },
                &s23,
            )
            .expect("pow_cuda");
            assert_close(
                &read_f32s(&pow_out),
                &[2.0, 4.0, 8.0, 3.0, 9.0, 27.0],
                1e-4,
                "pow_cuda",
            );
        }

        let after = execution_stats();
        assert!(after.cuda_ops > before.cuda_ops + 30);
        assert_eq!(
            after.cpu_fallback_ops, before.cpu_fallback_ops,
            "All Slice W3 CUDA ops MUST execute with cpu_fallback_ops == 0"
        );
    }
}
