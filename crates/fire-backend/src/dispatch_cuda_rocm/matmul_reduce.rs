//! Native CUDA matmul, batched GEMM, `addmm`, `outer`, multi-dim reduction, `lp_norm`, `cat`, and `pad`.

use fire_types::{DType, Device, FireError, FireResult, Shape, Strides};

use super::{
    as_cuda_buf, checked_byte_len, materialize_cuda_expanded, materialize_cuda_if_needed,
    CudaBufView,
};
use crate::cuda::kernels_core_ext::CudaReduceOp;
use crate::cuda::pool::CudaBuffer;
use crate::cuda::{CublasGemmParams, CudaContext};
use crate::{cpu, cuda, record_cuda_op, BinaryOp, ReduceOp, StorageBuffer, TensorView, UnaryOp};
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

/// CUDA FP16/BF16 matrix product with FP32 accumulation and output.
pub fn run_matmul_fp32_out(
    a: TensorView<'_>,
    b: TensorView<'_>,
) -> FireResult<(Shape, StorageBuffer)> {
    let Device::Cuda(ord) = a.device() else {
        return Err(FireError::DeviceMismatch(
            "matmul_fp32_out requires CUDA".into(),
        ));
    };
    if a.device() != b.device() {
        return Err(FireError::DeviceMismatch(
            "matmul_fp32_out requires one device".into(),
        ));
    }
    if !matches!(
        (a.dtype, b.dtype),
        (DType::F16, DType::F16) | (DType::BF16, DType::BF16)
    ) {
        return Err(FireError::DTypeMismatch(
            "matmul_fp32_out requires two matching FP16 or BF16 inputs".into(),
        ));
    }
    if a.shape.rank() != 2 || b.shape.rank() != 2 {
        return Err(FireError::ShapeMismatch(
            "matmul_fp32_out requires two matrices".into(),
        ));
    }
    let ctx = cuda::cuda_context_for_ordinal(ord)?;
    if !ctx.has_cublas() {
        return Err(FireError::BackendUnavailable(
            "matmul_fp32_out requires cuBLAS".into(),
        ));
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

#[cfg(test)]
mod tests {
    use super::super::upload_to_discrete_gpu;
    use super::*;
    use crate::cuda::ops_dispatch::{new_mock_cuda_context, MockCudaContextGuard};

    fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter()
            .flat_map(|&v| DType::f32_to_bf16_bits(v).to_le_bytes())
            .collect()
    }

    fn f16_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter()
            .flat_map(|&v| DType::f32_to_f16_bits(v).to_le_bytes())
            .collect()
    }

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|&v| v.to_le_bytes()).collect()
    }

    #[test]
    fn run_matmul_fp32_out_bf16_and_dtype_guards() -> FireResult<()> {
        let ord = 891usize;
        let dev = Device::Cuda(ord);
        let _guard = MockCudaContextGuard::install(ord, new_mock_cuda_context(ord)?);
        let shape = Shape::new(&[2, 2]);
        let strides = Strides::contiguous(&shape);

        let a_bf16 = upload_to_discrete_gpu(dev, &bf16_bytes(&[256.0, 1.0, 2.0, 3.0]))?;
        let b_bf16 = upload_to_discrete_gpu(dev, &bf16_bytes(&[1.0, 0.5, 1.0, -0.25]))?;
        let a_view = TensorView {
            buf: &a_bf16,
            shape: &shape,
            strides: &strides,
            offset: 0,
            dtype: DType::BF16,
        };
        let b_view = TensorView {
            buf: &b_bf16,
            shape: &shape,
            strides: &strides,
            offset: 0,
            dtype: DType::BF16,
        };
        let (out_shape, out_buf) = run_matmul_fp32_out(a_view, b_view)?;
        assert_eq!(out_shape, shape);
        let out_bytes = out_buf.copy_to_host_bytes()?;
        assert_eq!(out_bytes.len(), 4 * DType::F32.byte_size());
        let got: Vec<f32> = out_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        assert_eq!(got, vec![257.0, 127.75, 5.0, 0.25]);

        let a_f16 = upload_to_discrete_gpu(dev, &f16_bytes(&[1.0, 2.0, 3.0, 4.0]))?;
        let a_f16_view = TensorView {
            buf: &a_f16,
            shape: &shape,
            strides: &strides,
            offset: 0,
            dtype: DType::F16,
        };
        assert!(matches!(
            run_matmul_fp32_out(a_f16_view, b_view),
            Err(FireError::DTypeMismatch(_))
        ));
        assert!(matches!(
            run_matmul_fp32_out(a_view, a_f16_view),
            Err(FireError::DTypeMismatch(_))
        ));

        let a_f32 = upload_to_discrete_gpu(dev, &f32_bytes(&[1.0, 2.0, 3.0, 4.0]))?;
        let a_f32_view = TensorView {
            buf: &a_f32,
            shape: &shape,
            strides: &strides,
            offset: 0,
            dtype: DType::F32,
        };
        assert!(matches!(
            run_matmul_fp32_out(a_f32_view, a_f32_view),
            Err(FireError::DTypeMismatch(_))
        ));
        Ok(())
    }
}
