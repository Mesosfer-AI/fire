use std::sync::Arc;

use fire_alloc::{CpuSlabPool, PooledCpuBuffer};
use fire_types::{DType, FireError, FireResult, Shape, Strides};

use crate::cpu::{
    ensure_float_dtype, materialize_contiguous, read_f64_at, require_cpu_buf, write_f64_at,
};
use crate::dispatch_dropin::{ScatterReduceMode, SegmentReduceMode};
use crate::TensorView;

use super::super::{
    axis_layout, checked_out_bytes, ensure_index_dtype, ensure_real_scalar_dtype,
    quantize_to_dtype_f64, read_i128_any, slice_base_offset, validate_dim_or_scalar,
    view_elem_offset, write_i128_any,
};

pub(crate) fn validate_scatter_reduce(
    input: &TensorView<'_>,
    dim: usize,
    index: &TensorView<'_>,
    src: &TensorView<'_>,
    op: &str,
) -> FireResult<()> {
    ensure_real_scalar_dtype(input.dtype, op)?;
    if input.dtype != src.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: input dtype ({}) must match src dtype ({})",
            input.dtype, src.dtype
        )));
    }
    ensure_index_dtype(index.dtype, op)?;
    validate_dim_or_scalar(input.shape, dim, op)?;

    let rank = input.shape.rank();
    if index.shape.rank() != rank {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: index rank {} must match input rank {rank}",
            index.shape.rank()
        )));
    }
    if src.shape.rank() != rank {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: src rank {} must match input rank {rank}",
            src.shape.rank()
        )));
    }
    let idx_numel = index.shape.checked_numel()?;
    if idx_numel == 0 {
        return Ok(());
    }
    let in_dims = input.shape.dims();
    let idx_dims = index.shape.dims();
    let src_dims = src.shape.dims();
    for d in 0..rank {
        if d != dim && idx_dims[d] > in_dims[d] {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: index shape {} exceeds input shape {} at dim {d}",
                index.shape, input.shape
            )));
        }
        if idx_dims[d] > src_dims[d] {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: index shape {} exceeds src shape {} at dim {d}",
                index.shape, src.shape
            )));
        }
    }
    Ok(())
}

pub(crate) fn validate_scatter_reduce_backward(
    grad_out: &TensorView<'_>,
    input: &TensorView<'_>,
    output: &TensorView<'_>,
    dim: usize,
    index: &TensorView<'_>,
    src: &TensorView<'_>,
) -> FireResult<()> {
    ensure_float_dtype(input.dtype, "scatter_reduce_backward")?;
    validate_scatter_reduce(input, dim, index, src, "scatter_reduce_backward")?;
    if grad_out.dtype != input.dtype || output.dtype != input.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "scatter_reduce_backward: dtype mismatch (grad_out={}, output={}, input={})",
            grad_out.dtype, output.dtype, input.dtype
        )));
    }
    if grad_out.shape != input.shape {
        return Err(FireError::ShapeMismatch(format!(
            "scatter_reduce_backward: grad_out shape {} must match input shape {}",
            grad_out.shape, input.shape
        )));
    }
    if output.shape != input.shape {
        return Err(FireError::ShapeMismatch(format!(
            "scatter_reduce_backward: output shape {} must match input shape {}",
            output.shape, input.shape
        )));
    }
    Ok(())
}

#[inline]
fn check_scatter_index(raw: i128, dim_size: usize, dim: usize, op: &str) -> FireResult<usize> {
    if raw < 0 || raw >= (dim_size as i128) {
        return Err(FireError::OutOfBounds(format!(
            "{op}: index {raw} is out of bounds for dim {dim} with size {dim_size}"
        )));
    }
    Ok(raw as usize)
}

#[inline]
fn combine_amax_f64(acc: f64, v: f64) -> f64 {
    if acc.is_nan() || v.is_nan() {
        f64::NAN
    } else if v > acc {
        v
    } else {
        acc
    }
}

#[inline]
fn combine_amin_f64(acc: f64, v: f64) -> f64 {
    if acc.is_nan() || v.is_nan() {
        f64::NAN
    } else if v < acc {
        v
    } else {
        acc
    }
}

/// Computes out-of-place `scatter_reduce(input, dim, index, src, mode, include_self)` on CPU.
pub fn run_scatter_reduce(
    pool: &Arc<CpuSlabPool>,
    input: TensorView<'_>,
    dim: usize,
    index: TensorView<'_>,
    src: TensorView<'_>,
    mode: ScatterReduceMode,
    include_self: bool,
) -> FireResult<PooledCpuBuffer> {
    validate_scatter_reduce(&input, dim, &index, &src, "scatter_reduce")?;
    let idx_buf = require_cpu_buf(&index)?;
    let src_buf = require_cpu_buf(&src)?;
    let mut out = materialize_contiguous(pool, input)?;

    let idx_numel = index.shape.checked_numel()?;
    if idx_numel == 0 {
        return Ok(out);
    }

    let rank = input.shape.rank();
    let in_dim_size = if rank == 0 {
        1
    } else {
        input.shape.dims()[dim]
    };
    if in_dim_size == 0 {
        return Err(FireError::OutOfBounds(format!(
            "scatter_reduce: non-empty index cannot scatter into dim {dim} of size 0"
        )));
    }

    let idx_bytes = idx_buf.as_slice();
    let src_bytes = src_buf.as_slice();
    let in_numel = input.shape.checked_numel()?;
    let dst_bytes = out.as_mut_slice();

    let out_strides = Strides::contiguous(input.shape);
    let out_s = out_strides.as_slice();
    let idx_dims = index.shape.dims();
    let src_s = src.strides.as_slice();

    if input.dtype.is_floating_point() {
        let mut acc = Vec::with_capacity(in_numel);
        for flat in 0..in_numel {
            acc.push(read_f64_at(dst_bytes, input.dtype, flat)?);
        }
        let mut counts = vec![0usize; in_numel];

        for flat in 0..idx_numel {
            let idx_pos = view_elem_offset(&index, flat);
            let raw = read_i128_any(idx_bytes, index.dtype, idx_pos, "scatter_reduce")?;
            let dst_d = check_scatter_index(raw, in_dim_size, dim, "scatter_reduce")?;

            let (dst_elem, src_elem) = if rank == 0 {
                (0usize, src.offset)
            } else {
                let mut rem = flat;
                let mut de = 0usize;
                let mut se = src.offset;
                for d in (0..rank).rev() {
                    let c = rem % idx_dims[d];
                    rem /= idx_dims[d];
                    se += c * src_s[d];
                    de += if d == dim { dst_d } else { c } * out_s[d];
                }
                (de, se)
            };

            let sv = read_f64_at(src_bytes, src.dtype, src_elem)?;
            let c = counts[dst_elem];
            if c == 0 && !include_self {
                acc[dst_elem] = sv;
            } else {
                acc[dst_elem] = match mode {
                    ScatterReduceMode::Sum | ScatterReduceMode::Mean => acc[dst_elem] + sv,
                    ScatterReduceMode::Prod => acc[dst_elem] * sv,
                    ScatterReduceMode::Amax => combine_amax_f64(acc[dst_elem], sv),
                    ScatterReduceMode::Amin => combine_amin_f64(acc[dst_elem], sv),
                };
            }
            counts[dst_elem] = c + 1;
        }

        if mode == ScatterReduceMode::Mean {
            for (slot, &c) in acc.iter_mut().zip(counts.iter()) {
                if c > 0 {
                    let denom = c + usize::from(include_self);
                    *slot /= denom as f64;
                }
            }
        }
        for (flat, &v) in acc.iter().enumerate() {
            write_f64_at(dst_bytes, input.dtype, flat, v)?;
        }
    } else {
        let mut acc = Vec::with_capacity(in_numel);
        for flat in 0..in_numel {
            acc.push(read_i128_any(
                dst_bytes,
                input.dtype,
                flat,
                "scatter_reduce",
            )?);
        }
        let mut counts = vec![0usize; in_numel];

        for flat in 0..idx_numel {
            let idx_pos = view_elem_offset(&index, flat);
            let raw = read_i128_any(idx_bytes, index.dtype, idx_pos, "scatter_reduce")?;
            let dst_d = check_scatter_index(raw, in_dim_size, dim, "scatter_reduce")?;

            let (dst_elem, src_elem) = if rank == 0 {
                (0usize, src.offset)
            } else {
                let mut rem = flat;
                let mut de = 0usize;
                let mut se = src.offset;
                for d in (0..rank).rev() {
                    let c = rem % idx_dims[d];
                    rem /= idx_dims[d];
                    se += c * src_s[d];
                    de += if d == dim { dst_d } else { c } * out_s[d];
                }
                (de, se)
            };

            let sv = read_i128_any(src_bytes, src.dtype, src_elem, "scatter_reduce")?;
            let c = counts[dst_elem];
            if c == 0 && !include_self {
                acc[dst_elem] = sv;
            } else {
                acc[dst_elem] = match mode {
                    ScatterReduceMode::Sum | ScatterReduceMode::Mean => {
                        acc[dst_elem].wrapping_add(sv)
                    }
                    ScatterReduceMode::Prod => acc[dst_elem].wrapping_mul(sv),
                    ScatterReduceMode::Amax => acc[dst_elem].max(sv),
                    ScatterReduceMode::Amin => acc[dst_elem].min(sv),
                };
            }
            counts[dst_elem] = c + 1;
        }

        if mode == ScatterReduceMode::Mean {
            for (slot, &c) in acc.iter_mut().zip(counts.iter()) {
                if c > 0 {
                    let denom = (c + usize::from(include_self)) as i128;
                    *slot /= denom;
                }
            }
        }
        for (flat, &v) in acc.iter().enumerate() {
            write_i128_any(dst_bytes, input.dtype, flat, v, "scatter_reduce")?;
        }
    }
    Ok(out)
}

/// Computes exact analytical `(grad_input, grad_src)` for `scatter_reduce` on CPU,
/// handling `include_self`, zero factors in `Prod` without division-by-zero, and equal tie-splitting
/// in `Amax`/`Amin`.
#[allow(clippy::too_many_arguments)]
pub fn run_scatter_reduce_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    input: TensorView<'_>,
    output: TensorView<'_>,
    dim: usize,
    index: TensorView<'_>,
    src: TensorView<'_>,
    mode: ScatterReduceMode,
    include_self: bool,
) -> FireResult<(PooledCpuBuffer, PooledCpuBuffer)> {
    validate_scatter_reduce_backward(&grad_out, &input, &output, dim, &index, &src)?;
    let dtype = input.dtype;
    let in_numel = input.shape.checked_numel()?;
    let src_numel = src.shape.checked_numel()?;
    let idx_numel = index.shape.checked_numel()?;

    let mut grad_in_buf = materialize_contiguous(pool, grad_out)?;
    let mut grad_src_buf = pool.alloc_zeroed(checked_out_bytes(
        src_numel,
        dtype,
        "scatter_reduce_backward",
    )?)?;

    let is_extrema = matches!(mode, ScatterReduceMode::Amax | ScatterReduceMode::Amin);
    if idx_numel == 0 {
        if is_extrema && in_numel > 0 {
            let out_mat = materialize_contiguous(pool, output)?;
            let out_bytes = out_mat.as_slice();
            let gi_dst = grad_in_buf.as_mut_slice();
            for flat in 0..in_numel {
                if read_f64_at(out_bytes, dtype, flat)?.is_nan() {
                    write_f64_at(gi_dst, dtype, flat, f64::NAN)?;
                }
            }
        }
        return Ok((grad_in_buf, grad_src_buf));
    }

    let rank = input.shape.rank();
    let in_dim_size = if rank == 0 {
        1
    } else {
        input.shape.dims()[dim]
    };
    if in_dim_size == 0 {
        return Err(FireError::OutOfBounds(format!(
            "scatter_reduce_backward: non-empty index cannot scatter into dim {dim} of size 0"
        )));
    }

    let g_mat = materialize_contiguous(pool, grad_out)?;
    let in_mat = materialize_contiguous(pool, input)?;
    let out_mat = materialize_contiguous(pool, output)?;
    let idx_mat = materialize_contiguous(pool, index)?;
    let src_mat = materialize_contiguous(pool, src)?;

    let g_bytes = g_mat.as_slice();
    let in_bytes = in_mat.as_slice();
    let out_bytes = out_mat.as_slice();
    let idx_bytes = idx_mat.as_slice();
    let src_bytes = src_mat.as_slice();

    let in_strides = Strides::contiguous(input.shape);
    let idx_strides = Strides::contiguous(index.shape);
    let src_strides = Strides::contiguous(src.shape);
    let in_s = in_strides.as_slice();
    let idx_s = idx_strides.as_slice();
    let src_s = src_strides.as_slice();
    let idx_dims = index.shape.dims();

    let mut grad_in_f64 = Vec::with_capacity(in_numel);
    for flat in 0..in_numel {
        let g = read_f64_at(g_bytes, dtype, flat)?;
        if is_extrema && read_f64_at(out_bytes, dtype, flat)?.is_nan() {
            grad_in_f64.push(f64::NAN);
        } else {
            grad_in_f64.push(g);
        }
    }
    let mut grad_src_f64 = vec![0.0f64; src_numel];

    let slices_idx: usize = if rank == 0 {
        1
    } else {
        idx_dims
            .iter()
            .enumerate()
            .filter(|&(d, _)| d != dim)
            .map(|(_, &sz)| sz)
            .product()
    };
    let idx_dim_len = if rank == 0 { 1 } else { idx_dims[dim] };
    let in_dim_stride = if rank == 0 { 1 } else { in_s[dim] };
    let idx_dim_stride = if rank == 0 { 1 } else { idx_s[dim] };
    let src_dim_stride = if rank == 0 { 1 } else { src_s[dim] };

    let mut slice_counts = vec![0usize; in_dim_size];
    let mut slice_ties = vec![0usize; in_dim_size];
    let mut slice_zeros = vec![0usize; in_dim_size];
    let mut slice_nz_prod = vec![1.0f64; in_dim_size];
    let mut slice_dst_d = vec![0usize; idx_dim_len];
    let mut slice_src_v = vec![0.0f64; idx_dim_len];

    for sid in 0..slices_idx {
        let (in_base, idx_base, src_base) = if rank == 0 {
            (0usize, 0usize, 0usize)
        } else {
            let mut rem = sid;
            let mut ib = 0usize;
            let mut kb = 0usize;
            let mut sb = 0usize;
            for d in (0..rank).rev() {
                if d == dim {
                    continue;
                }
                let sz = idx_dims[d];
                let c = rem % sz;
                rem /= sz;
                ib += c * in_s[d];
                kb += c * idx_s[d];
                sb += c * src_s[d];
            }
            (ib, kb, sb)
        };

        slice_counts.fill(0);
        if matches!(mode, ScatterReduceMode::Amax | ScatterReduceMode::Amin) {
            slice_ties.fill(0);
        } else if mode == ScatterReduceMode::Prod {
            slice_zeros.fill(0);
            slice_nz_prod.fill(1.0);
        }

        // Pass A: validate indices and collect per-slot statistics for this independent slice.
        for k in 0..idx_dim_len {
            let raw = read_i128_any(
                idx_bytes,
                index.dtype,
                idx_base + k * idx_dim_stride,
                "scatter_reduce_backward",
            )?;
            let dst_d = check_scatter_index(raw, in_dim_size, dim, "scatter_reduce_backward")?;
            slice_dst_d[k] = dst_d;
            slice_counts[dst_d] += 1;

            let sv = read_f64_at(src_bytes, dtype, src_base + k * src_dim_stride)?;
            slice_src_v[k] = sv;
            match mode {
                ScatterReduceMode::Amax | ScatterReduceMode::Amin => {
                    let ov = read_f64_at(out_bytes, dtype, in_base + dst_d * in_dim_stride)?;
                    if sv == ov {
                        slice_ties[dst_d] += 1;
                    }
                }
                ScatterReduceMode::Prod => {
                    if sv == 0.0 {
                        slice_zeros[dst_d] += 1;
                    } else {
                        slice_nz_prod[dst_d] *= sv;
                    }
                }
                ScatterReduceMode::Sum | ScatterReduceMode::Mean => {}
            }
        }

        // Pass B: finalize `grad_input` for every touched slot in this slice.
        for dst_d in 0..in_dim_size {
            let c = slice_counts[dst_d];
            if c == 0 {
                continue;
            }
            let dst_pos = in_base + dst_d * in_dim_stride;
            let g = read_f64_at(g_bytes, dtype, dst_pos)?;
            match mode {
                ScatterReduceMode::Sum => {
                    if !include_self {
                        grad_in_f64[dst_pos] = 0.0;
                    }
                }
                ScatterReduceMode::Mean => {
                    if include_self {
                        grad_in_f64[dst_pos] = g / ((c + 1) as f64);
                    } else {
                        grad_in_f64[dst_pos] = 0.0;
                    }
                }
                ScatterReduceMode::Amax | ScatterReduceMode::Amin => {
                    if include_self {
                        let iv = read_f64_at(in_bytes, dtype, dst_pos)?;
                        let ov = read_f64_at(out_bytes, dtype, dst_pos)?;
                        if ov.is_nan() {
                            grad_in_f64[dst_pos] = f64::NAN;
                        } else {
                            if iv == ov {
                                slice_ties[dst_d] += 1;
                            }
                            let tc = slice_ties[dst_d];
                            grad_in_f64[dst_pos] = if iv == ov && tc > 0 {
                                g / (tc as f64)
                            } else {
                                0.0
                            };
                        }
                    } else {
                        grad_in_f64[dst_pos] = 0.0;
                    }
                }
                ScatterReduceMode::Prod => {
                    if include_self {
                        let iv = read_f64_at(in_bytes, dtype, dst_pos)?;
                        if iv == 0.0 {
                            slice_zeros[dst_d] += 1;
                        } else {
                            slice_nz_prod[dst_d] *= iv;
                        }
                        let nzp = slice_nz_prod[dst_d];
                        let zc = slice_zeros[dst_d];
                        let prod_other = if nzp.is_finite() && iv.is_finite() {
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
                            let mut p = 1.0f64;
                            for k in 0..idx_dim_len {
                                if slice_dst_d[k] == dst_d {
                                    p *= slice_src_v[k];
                                }
                            }
                            p
                        };
                        grad_in_f64[dst_pos] = g * prod_other;
                    } else {
                        grad_in_f64[dst_pos] = 0.0;
                    }
                }
            }
        }

        // Pass C: compute `grad_src` for every scattered element in this slice.
        for k in 0..idx_dim_len {
            let dst_d = slice_dst_d[k];
            let dst_pos = in_base + dst_d * in_dim_stride;
            let src_pos = src_base + k * src_dim_stride;
            let g = read_f64_at(g_bytes, dtype, dst_pos)?;
            grad_src_f64[src_pos] = match mode {
                ScatterReduceMode::Sum => g,
                ScatterReduceMode::Mean => {
                    let denom = slice_counts[dst_d] + usize::from(include_self);
                    g / (denom as f64)
                }
                ScatterReduceMode::Amax | ScatterReduceMode::Amin => {
                    let sv = slice_src_v[k];
                    let ov = read_f64_at(out_bytes, dtype, dst_pos)?;
                    if ov.is_nan() {
                        f64::NAN
                    } else {
                        let tc = slice_ties[dst_d];
                        if sv == ov && tc > 0 {
                            g / (tc as f64)
                        } else {
                            0.0
                        }
                    }
                }
                ScatterReduceMode::Prod => {
                    let sv = slice_src_v[k];
                    let nzp = slice_nz_prod[dst_d];
                    let zc = slice_zeros[dst_d];
                    let prod_other = if nzp.is_finite() && sv.is_finite() {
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
                            read_f64_at(in_bytes, dtype, dst_pos)?
                        } else {
                            1.0
                        };
                        for j in 0..idx_dim_len {
                            if j != k && slice_dst_d[j] == dst_d {
                                p *= slice_src_v[j];
                            }
                        }
                        p
                    };
                    g * prod_other
                }
            };
        }
    }

    let gi_dst = grad_in_buf.as_mut_slice();
    for (flat, &v) in grad_in_f64.iter().enumerate() {
        write_f64_at(gi_dst, dtype, flat, v)?;
    }
    let gs_dst = grad_src_buf.as_mut_slice();
    for (flat, &v) in grad_src_f64.iter().enumerate() {
        write_f64_at(gs_dst, dtype, flat, v)?;
    }
    Ok((grad_in_buf, grad_src_buf))
}

pub(crate) fn validate_segment_reduce(
    data: &TensorView<'_>,
    lengths: &[usize],
    axis: usize,
    mode: SegmentReduceMode,
    op: &str,
) -> FireResult<Shape> {
    if mode == SegmentReduceMode::Mean {
        ensure_float_dtype(data.dtype, op)?;
    } else {
        ensure_real_scalar_dtype(data.dtype, op)?;
    }
    let rank = data.shape.rank();
    if rank == 0 || axis >= rank {
        return Err(FireError::InvalidArgument(format!(
            "{op}: axis {axis} out of range for shape {}",
            data.shape
        )));
    }
    let total_len = lengths
        .iter()
        .try_fold(0usize, |acc, &l| acc.checked_add(l))
        .ok_or_else(|| {
            FireError::InvalidArgument(format!("{op}: sum of lengths overflows usize"))
        })?;
    let axis_len = data.shape.dims()[axis];
    if total_len != axis_len {
        return Err(FireError::InvalidArgument(format!(
            "{op}: sum of lengths ({total_len}) must equal data.shape[{axis}] ({axis_len})"
        )));
    }
    let mut out_dims = data.shape.dims().to_vec();
    out_dims[axis] = lengths.len();
    Shape::try_new(&out_dims)
}

pub(crate) fn validate_segment_reduce_backward(
    grad_out: &TensorView<'_>,
    data: &TensorView<'_>,
    output: &TensorView<'_>,
    lengths: &[usize],
    axis: usize,
    mode: SegmentReduceMode,
) -> FireResult<Shape> {
    ensure_float_dtype(data.dtype, "segment_reduce_backward")?;
    let out_shape = validate_segment_reduce(data, lengths, axis, mode, "segment_reduce_backward")?;
    if grad_out.dtype != data.dtype || output.dtype != data.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "segment_reduce_backward: dtype mismatch (grad_out={}, output={}, data={})",
            grad_out.dtype, output.dtype, data.dtype
        )));
    }
    if grad_out.shape != &out_shape {
        return Err(FireError::ShapeMismatch(format!(
            "segment_reduce_backward: grad_out shape {} must match expected {out_shape}",
            grad_out.shape
        )));
    }
    if output.shape != &out_shape {
        return Err(FireError::ShapeMismatch(format!(
            "segment_reduce_backward: output shape {} must match expected {out_shape}",
            output.shape
        )));
    }
    Ok(out_shape)
}

#[inline]
pub(crate) fn empty_segment_value_f64(mode: SegmentReduceMode, initial: Option<f64>) -> f64 {
    if let Some(v) = initial {
        return v;
    }
    match mode {
        SegmentReduceMode::Sum => 0.0,
        SegmentReduceMode::Prod => 1.0,
        SegmentReduceMode::Mean => f64::NAN,
        SegmentReduceMode::Max => f64::NEG_INFINITY,
        SegmentReduceMode::Min => f64::INFINITY,
    }
}

#[inline]
pub(crate) fn empty_segment_value_i64(
    mode: SegmentReduceMode,
    dtype: DType,
    initial: Option<f64>,
) -> i64 {
    if let Some(v) = initial {
        return v as i64;
    }
    match mode {
        SegmentReduceMode::Sum => 0,
        SegmentReduceMode::Prod => 1,
        SegmentReduceMode::Mean => 0,
        SegmentReduceMode::Max => match dtype {
            DType::I8 => i64::from(i8::MIN),
            DType::I16 => i64::from(i16::MIN),
            DType::U8 | DType::U16 | DType::U32 | DType::U64 | DType::Bool => 0,
            DType::I32 => i64::from(i32::MIN),
            DType::I64 => i64::MIN,
            _ => i64::MIN,
        },
        SegmentReduceMode::Min => match dtype {
            DType::I8 => i64::from(i8::MAX),
            DType::I16 => i64::from(i16::MAX),
            DType::U8 => i64::from(u8::MAX),
            DType::U16 => i64::from(u16::MAX),
            DType::U32 => i64::from(u32::MAX),
            DType::U64 => u64::MAX as i64,
            DType::I32 => i64::from(i32::MAX),
            DType::I64 => i64::MAX,
            DType::Bool => 1,
            _ => i64::MAX,
        },
    }
}

#[inline]
fn empty_segment_value_i128(mode: SegmentReduceMode, dtype: DType, initial: Option<f64>) -> i128 {
    if let Some(v) = initial {
        return if dtype == DType::U64 && v >= 0.0 {
            i128::from(v as u64)
        } else {
            v as i128
        };
    }
    match mode {
        SegmentReduceMode::Sum => 0,
        SegmentReduceMode::Prod => 1,
        SegmentReduceMode::Mean => 0,
        SegmentReduceMode::Max => match dtype {
            DType::I8 => i128::from(i8::MIN),
            DType::I16 => i128::from(i16::MIN),
            DType::I32 => i128::from(i32::MIN),
            DType::I64 => i128::from(i64::MIN),
            DType::U8 | DType::U16 | DType::U32 | DType::U64 | DType::Bool => 0,
            _ => i128::from(i64::MIN),
        },
        SegmentReduceMode::Min => match dtype {
            DType::I8 => i128::from(i8::MAX),
            DType::I16 => i128::from(i16::MAX),
            DType::I32 => i128::from(i32::MAX),
            DType::I64 => i128::from(i64::MAX),
            DType::U8 => i128::from(u8::MAX),
            DType::U16 => i128::from(u16::MAX),
            DType::U32 => i128::from(u32::MAX),
            DType::U64 => i128::from(u64::MAX),
            DType::Bool => 1,
            _ => i128::from(i64::MAX),
        },
    }
}

/// Computes ragged `segment_reduce(data, lengths, axis, mode, initial)` on CPU.
pub fn run_segment_reduce(
    pool: &Arc<CpuSlabPool>,
    data: TensorView<'_>,
    lengths: &[usize],
    axis: usize,
    mode: SegmentReduceMode,
    initial: Option<f64>,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    let out_shape = validate_segment_reduce(&data, lengths, axis, mode, "segment_reduce")?;
    let src_buf = require_cpu_buf(&data)?;
    let out_numel = out_shape.checked_numel()?;
    let mut out = pool.alloc_zeroed(checked_out_bytes(out_numel, data.dtype, "segment_reduce")?)?;
    if out_numel == 0 {
        return Ok((out_shape, out));
    }

    let (outer, _, inner) = axis_layout(data.shape, axis);
    let num_segs = lengths.len();
    let dim_stride = data.strides.as_slice()[axis];
    let src_bytes = src_buf.as_slice();
    let dst_bytes = out.as_mut_slice();

    let mut offsets = Vec::with_capacity(num_segs);
    let mut running = 0usize;
    for &len in lengths {
        offsets.push(running);
        running += len;
    }

    if data.dtype.is_floating_point() {
        let init_q = initial.map(|v| quantize_to_dtype_f64(v, data.dtype));
        let empty_val = empty_segment_value_f64(mode, init_q);
        for o in 0..outer {
            for i in 0..inner {
                let base = slice_base_offset(data.shape, data.strides, data.offset, axis, o, i);
                for s in 0..num_segs {
                    let len = lengths[s];
                    let off = offsets[s];
                    let res = if len == 0 {
                        empty_val
                    } else {
                        match mode {
                            SegmentReduceMode::Sum => {
                                let mut acc = init_q.unwrap_or(0.0);
                                for k in 0..len {
                                    acc += read_f64_at(
                                        src_bytes,
                                        data.dtype,
                                        base + (off + k) * dim_stride,
                                    )?;
                                }
                                acc
                            }
                            SegmentReduceMode::Prod => {
                                let mut acc = init_q.unwrap_or(1.0);
                                for k in 0..len {
                                    acc *= read_f64_at(
                                        src_bytes,
                                        data.dtype,
                                        base + (off + k) * dim_stride,
                                    )?;
                                }
                                acc
                            }
                            SegmentReduceMode::Mean => {
                                let mut acc = init_q.unwrap_or(0.0);
                                for k in 0..len {
                                    acc += read_f64_at(
                                        src_bytes,
                                        data.dtype,
                                        base + (off + k) * dim_stride,
                                    )?;
                                }
                                acc / (len as f64)
                            }
                            SegmentReduceMode::Max => {
                                let mut acc = init_q.unwrap_or(f64::NEG_INFINITY);
                                for k in 0..len {
                                    let v = read_f64_at(
                                        src_bytes,
                                        data.dtype,
                                        base + (off + k) * dim_stride,
                                    )?;
                                    acc = combine_amax_f64(acc, v);
                                }
                                acc
                            }
                            SegmentReduceMode::Min => {
                                let mut acc = init_q.unwrap_or(f64::INFINITY);
                                for k in 0..len {
                                    let v = read_f64_at(
                                        src_bytes,
                                        data.dtype,
                                        base + (off + k) * dim_stride,
                                    )?;
                                    acc = combine_amin_f64(acc, v);
                                }
                                acc
                            }
                        }
                    };
                    write_f64_at(dst_bytes, data.dtype, (o * num_segs + s) * inner + i, res)?;
                }
            }
        }
    } else {
        let empty_val = empty_segment_value_i128(mode, data.dtype, initial);
        let init_i = initial.map(|v| {
            if data.dtype == DType::U64 && v >= 0.0 {
                i128::from(v as u64)
            } else {
                v as i128
            }
        });
        for o in 0..outer {
            for i in 0..inner {
                let base = slice_base_offset(data.shape, data.strides, data.offset, axis, o, i);
                for s in 0..num_segs {
                    let len = lengths[s];
                    let off = offsets[s];
                    let res = if len == 0 {
                        empty_val
                    } else {
                        match mode {
                            SegmentReduceMode::Sum => {
                                let mut acc = init_i.unwrap_or(0);
                                for k in 0..len {
                                    let v = read_i128_any(
                                        src_bytes,
                                        data.dtype,
                                        base + (off + k) * dim_stride,
                                        "segment_reduce",
                                    )?;
                                    acc = acc.wrapping_add(v);
                                }
                                acc
                            }
                            SegmentReduceMode::Prod => {
                                let mut acc = init_i.unwrap_or(1);
                                for k in 0..len {
                                    let v = read_i128_any(
                                        src_bytes,
                                        data.dtype,
                                        base + (off + k) * dim_stride,
                                        "segment_reduce",
                                    )?;
                                    acc = acc.wrapping_mul(v);
                                }
                                acc
                            }
                            SegmentReduceMode::Mean => 0,
                            SegmentReduceMode::Max => {
                                let mut acc = init_i.unwrap_or(i128::MIN);
                                for k in 0..len {
                                    let v = read_i128_any(
                                        src_bytes,
                                        data.dtype,
                                        base + (off + k) * dim_stride,
                                        "segment_reduce",
                                    )?;
                                    if v > acc {
                                        acc = v;
                                    }
                                }
                                acc
                            }
                            SegmentReduceMode::Min => {
                                let mut acc = init_i.unwrap_or(i128::MAX);
                                for k in 0..len {
                                    let v = read_i128_any(
                                        src_bytes,
                                        data.dtype,
                                        base + (off + k) * dim_stride,
                                        "segment_reduce",
                                    )?;
                                    if v < acc {
                                        acc = v;
                                    }
                                }
                                acc
                            }
                        }
                    };
                    write_i128_any(
                        dst_bytes,
                        data.dtype,
                        (o * num_segs + s) * inner + i,
                        res,
                        "segment_reduce",
                    )?;
                }
            }
        }
    }
    Ok((out_shape, out))
}

/// Computes exact analytical `grad_data` for `segment_reduce` on CPU.
#[allow(clippy::too_many_arguments)]
pub fn run_segment_reduce_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    data: TensorView<'_>,
    output: TensorView<'_>,
    lengths: &[usize],
    axis: usize,
    mode: SegmentReduceMode,
    initial: Option<f64>,
) -> FireResult<PooledCpuBuffer> {
    let _out_shape =
        validate_segment_reduce_backward(&grad_out, &data, &output, lengths, axis, mode)?;
    let dtype = data.dtype;
    let data_numel = data.shape.checked_numel()?;
    let mut grad_data = pool.alloc_zeroed(checked_out_bytes(
        data_numel,
        dtype,
        "segment_reduce_backward",
    )?)?;
    if data_numel == 0 {
        return Ok(grad_data);
    }

    let g_mat = materialize_contiguous(pool, grad_out)?;
    let d_mat = materialize_contiguous(pool, data)?;
    let o_mat = materialize_contiguous(pool, output)?;
    let g_bytes = g_mat.as_slice();
    let d_bytes = d_mat.as_slice();
    let o_bytes = o_mat.as_slice();
    let gd_bytes = grad_data.as_mut_slice();

    let (outer, axis_len, inner) = axis_layout(data.shape, axis);
    let num_segs = lengths.len();
    let init_q = initial.map(|v| quantize_to_dtype_f64(v, dtype));

    let mut offsets = Vec::with_capacity(num_segs);
    let mut running = 0usize;
    for &len in lengths {
        offsets.push(running);
        running += len;
    }

    let mut seg_vals = Vec::new();
    for o in 0..outer {
        for i in 0..inner {
            for s in 0..num_segs {
                let len = lengths[s];
                if len == 0 {
                    continue;
                }
                let off = offsets[s];
                let out_pos = (o * num_segs + s) * inner + i;
                let g = read_f64_at(g_bytes, dtype, out_pos)?;
                let ov = read_f64_at(o_bytes, dtype, out_pos)?;

                match mode {
                    SegmentReduceMode::Sum => {
                        for k in 0..len {
                            let d_pos = (o * axis_len + off + k) * inner + i;
                            write_f64_at(gd_bytes, dtype, d_pos, g)?;
                        }
                    }
                    SegmentReduceMode::Mean => {
                        let g_scaled = g / (len as f64);
                        for k in 0..len {
                            let d_pos = (o * axis_len + off + k) * inner + i;
                            write_f64_at(gd_bytes, dtype, d_pos, g_scaled)?;
                        }
                    }
                    SegmentReduceMode::Max | SegmentReduceMode::Min => {
                        seg_vals.clear();
                        let matches_out = |v: f64| (v.is_nan() && ov.is_nan()) || (v == ov);
                        let mut ties = usize::from(init_q.is_some_and(matches_out));
                        for k in 0..len {
                            let d_pos = (o * axis_len + off + k) * inner + i;
                            let v = read_f64_at(d_bytes, dtype, d_pos)?;
                            seg_vals.push(v);
                            if matches_out(v) {
                                ties += 1;
                            }
                        }
                        let share = if ties > 0 { g / (ties as f64) } else { 0.0 };
                        for (k, &v) in seg_vals.iter().enumerate() {
                            let d_pos = (o * axis_len + off + k) * inner + i;
                            let grad_val = if matches_out(v) && ties > 0 {
                                share
                            } else {
                                0.0
                            };
                            write_f64_at(gd_bytes, dtype, d_pos, grad_val)?;
                        }
                    }
                    SegmentReduceMode::Prod => {
                        seg_vals.clear();
                        let init_val = init_q.unwrap_or(1.0);
                        let mut zero_cnt = usize::from(init_val == 0.0);
                        let mut nz_prod = if init_val == 0.0 { 1.0 } else { init_val };
                        for k in 0..len {
                            let d_pos = (o * axis_len + off + k) * inner + i;
                            let v = read_f64_at(d_bytes, dtype, d_pos)?;
                            seg_vals.push(v);
                            if v == 0.0 {
                                zero_cnt += 1;
                            } else {
                                nz_prod *= v;
                            }
                        }
                        for (k, &v) in seg_vals.iter().enumerate() {
                            let prod_other = if nz_prod.is_finite() && v.is_finite() {
                                if v == 0.0 {
                                    if zero_cnt == 1 {
                                        nz_prod
                                    } else {
                                        0.0
                                    }
                                } else if zero_cnt > 0 {
                                    0.0
                                } else {
                                    nz_prod / v
                                }
                            } else {
                                let mut p = init_val;
                                for (j, &vj) in seg_vals.iter().enumerate() {
                                    if j != k {
                                        p *= vj;
                                    }
                                }
                                p
                            };
                            let d_pos = (o * axis_len + off + k) * inner + i;
                            write_f64_at(gd_bytes, dtype, d_pos, g * prod_other)?;
                        }
                    }
                }
            }
        }
    }
    Ok(grad_data)
}
