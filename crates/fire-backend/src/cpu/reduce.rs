//! CPU axis reductions (`sum`, `mean`, Welford `var`, `max`, `argmax`) and `softmax`/`log_softmax`.

use std::sync::Arc;

use fire_alloc::{CpuSlabPool, PooledCpuBuffer};
use fire_types::{DType, FireError, FireResult, Shape, Strides};

use crate::cpu::{ensure_float_dtype, read_float_at, require_cpu_buf, write_float_at};
use crate::{ReduceOp, TensorView};

/// Validates `dim` and computes the output shape for a reduction along `dim`.
pub(crate) fn reduce_output_shape(shape: &Shape, dim: usize, keepdim: bool) -> FireResult<Shape> {
    let dims = shape.dims();
    if dim >= dims.len() {
        return Err(FireError::InvalidArgument(format!(
            "Reduction dimension {dim} out of range for shape {shape}"
        )));
    }
    let mut out_dims = Vec::with_capacity(if keepdim { dims.len() } else { dims.len() - 1 });
    for (i, &d) in dims.iter().enumerate() {
        if i == dim {
            if keepdim {
                out_dims.push(1);
            }
        } else {
            out_dims.push(d);
        }
    }
    Ok(Shape::from(out_dims))
}

/// Computes the physical element base offset for slice `(o, k=0, i)` along reduction axis `dim`.
#[inline]
fn slice_base_offset(
    shape: &Shape,
    strides: &Strides,
    storage_offset: usize,
    dim: usize,
    mut o: usize,
    mut i: usize,
) -> usize {
    let dims = shape.dims();
    let s = strides.as_slice();
    let mut pos = storage_offset;

    for d in (0..dim).rev() {
        let sz = dims[d];
        if sz > 0 {
            let coord = o % sz;
            o /= sz;
            pos += coord * s[d];
        }
    }
    for d in (dim + 1..dims.len()).rev() {
        let sz = dims[d];
        if sz > 0 {
            let coord = i % sz;
            i /= sz;
            pos += coord * s[d];
        }
    }
    pos
}

/// Executes `sum`, `mean`, Welford population `var` (`unbiased=false`), or `max` along `dim`.
pub(crate) fn run_reduce(
    pool: &Arc<CpuSlabPool>,
    op: ReduceOp,
    x: TensorView<'_>,
    dim: usize,
    keepdim: bool,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    ensure_float_dtype(x.dtype, "reduce")?;
    let out_shape = reduce_output_shape(x.shape, dim, keepdim)?;
    let src_buf = require_cpu_buf(&x)?;

    let dims = x.shape.dims();
    let outer: usize = dims[..dim].iter().product();
    let reduce_len = dims[dim];
    let inner: usize = dims[dim + 1..].iter().product();
    let dim_stride = x.strides.as_slice()[dim];

    if reduce_len == 0 && matches!(op, ReduceOp::Max) {
        return Err(FireError::InvalidArgument(
            "Cannot compute max over an empty dimension".into(),
        ));
    }

    let out_numel = out_shape.numel();
    let mut out = pool.alloc_zeroed(out_numel * x.dtype.byte_size())?;
    if out_numel == 0 {
        return Ok((out_shape, out));
    }

    let src_bytes = src_buf.as_slice();
    let src_f32 = if x.dtype == DType::F32 {
        Some(src_buf.as_f32_slice())
    } else {
        None
    };

    for o in 0..outer {
        for i in 0..inner {
            let base = slice_base_offset(x.shape, x.strides, x.offset, dim, o, i);
            let val = reduce_slice(
                op, src_f32, src_bytes, x.dtype, base, dim_stride, reduce_len,
            )?;
            let out_idx = o * inner + i;
            if x.dtype == DType::F32 {
                out.as_f32_mut_slice()[out_idx] = val;
            } else {
                write_float_at(out.as_mut_slice(), x.dtype, out_idx, val)?;
            }
        }
    }

    Ok((out_shape, out))
}

#[inline]
fn read_elem_fast(
    src_f32: Option<&[f32]>,
    src_bytes: &[u8],
    dtype: DType,
    pos: usize,
) -> FireResult<f32> {
    if let Some(s) = src_f32 {
        s.get(pos).copied().ok_or_else(|| {
            FireError::OutOfBounds(format!(
                "Reduction index {pos} out of bounds for length {}",
                s.len()
            ))
        })
    } else {
        read_float_at(src_bytes, dtype, pos)
    }
}

fn reduce_slice(
    op: ReduceOp,
    src_f32: Option<&[f32]>,
    src_bytes: &[u8],
    dtype: DType,
    base: usize,
    dim_stride: usize,
    reduce_len: usize,
) -> FireResult<f32> {
    match op {
        ReduceOp::Sum => {
            let mut sum = 0.0f64;
            for k in 0..reduce_len {
                sum += read_elem_fast(src_f32, src_bytes, dtype, base + k * dim_stride)? as f64;
            }
            Ok(sum as f32)
        }
        ReduceOp::Mean => {
            if reduce_len == 0 {
                return Ok(f32::NAN);
            }
            let mut sum = 0.0f64;
            for k in 0..reduce_len {
                sum += read_elem_fast(src_f32, src_bytes, dtype, base + k * dim_stride)? as f64;
            }
            Ok((sum / reduce_len as f64) as f32)
        }
        ReduceOp::Var => {
            if reduce_len == 0 {
                return Ok(f32::NAN);
            }
            // Welford online population variance (unbiased = false, matching PyTorch var(unbiased=False)).
            let mut count = 0.0f64;
            let mut mean = 0.0f64;
            let mut m2 = 0.0f64;
            for k in 0..reduce_len {
                let v = read_elem_fast(src_f32, src_bytes, dtype, base + k * dim_stride)? as f64;
                count += 1.0;
                let delta = v - mean;
                mean += delta / count;
                let delta2 = v - mean;
                m2 += delta * delta2;
            }
            Ok((m2 / count) as f32)
        }
        ReduceOp::Max => {
            let mut best = read_elem_fast(src_f32, src_bytes, dtype, base)?;
            for k in 1..reduce_len {
                let v = read_elem_fast(src_f32, src_bytes, dtype, base + k * dim_stride)?;
                if v.is_nan() || (!best.is_nan() && v > best) {
                    best = v;
                }
            }
            Ok(best)
        }
    }
}

/// Computes `argmax` along `dim`, producing a compact `DType::I32` index buffer.
pub(crate) fn run_argmax(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    dim: usize,
    keepdim: bool,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    ensure_float_dtype(x.dtype, "argmax")?;
    let out_shape = reduce_output_shape(x.shape, dim, keepdim)?;
    let src_buf = require_cpu_buf(&x)?;

    let dims = x.shape.dims();
    let outer: usize = dims[..dim].iter().product();
    let reduce_len = dims[dim];
    let inner: usize = dims[dim + 1..].iter().product();
    let dim_stride = x.strides.as_slice()[dim];

    if reduce_len == 0 {
        return Err(FireError::InvalidArgument(
            "Cannot compute argmax over an empty dimension".into(),
        ));
    }

    let out_numel = out_shape.numel();
    let mut out = pool.alloc_zeroed(out_numel * DType::I32.byte_size())?;
    if out_numel == 0 {
        return Ok((out_shape, out));
    }

    let src_bytes = src_buf.as_slice();
    let src_f32 = if x.dtype == DType::F32 {
        Some(src_buf.as_f32_slice())
    } else {
        None
    };
    let dst = out.as_i32_mut_slice();

    for o in 0..outer {
        for i in 0..inner {
            let base = slice_base_offset(x.shape, x.strides, x.offset, dim, o, i);
            let mut best_idx = 0usize;
            let mut best_val = read_elem_fast(src_f32, src_bytes, x.dtype, base)?;
            for k in 1..reduce_len {
                let v = read_elem_fast(src_f32, src_bytes, x.dtype, base + k * dim_stride)?;
                if v > best_val {
                    best_val = v;
                    best_idx = k;
                }
            }
            dst[o * inner + i] = best_idx as i32;
        }
    }

    Ok((out_shape, out))
}

/// Computes numerically stable `softmax` or `log_softmax` along `dim`.
pub(crate) fn run_softmax(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    dim: usize,
    log: bool,
) -> FireResult<PooledCpuBuffer> {
    ensure_float_dtype(x.dtype, if log { "log_softmax" } else { "softmax" })?;
    let dims = x.shape.dims();
    if dim >= dims.len() {
        return Err(FireError::InvalidArgument(format!(
            "Softmax dimension {dim} out of range for shape {}",
            x.shape
        )));
    }
    let src_buf = require_cpu_buf(&x)?;
    let numel = x.shape.numel();
    let mut out = pool.alloc_zeroed(numel * x.dtype.byte_size())?;
    if numel == 0 {
        return Ok(out);
    }

    let outer: usize = dims[..dim].iter().product();
    let reduce_len = dims[dim];
    let inner: usize = dims[dim + 1..].iter().product();
    let dim_stride = x.strides.as_slice()[dim];

    let src_bytes = src_buf.as_slice();
    let src_f32 = if x.dtype == DType::F32 {
        Some(src_buf.as_f32_slice())
    } else {
        None
    };

    for o in 0..outer {
        for i in 0..inner {
            let base = slice_base_offset(x.shape, x.strides, x.offset, dim, o, i);
            let mut max_val = f64::NEG_INFINITY;
            for k in 0..reduce_len {
                let v = read_elem_fast(src_f32, src_bytes, x.dtype, base + k * dim_stride)? as f64;
                if v > max_val {
                    max_val = v;
                }
            }
            let mut sum_exp = 0.0f64;
            for k in 0..reduce_len {
                let v = read_elem_fast(src_f32, src_bytes, x.dtype, base + k * dim_stride)? as f64;
                sum_exp += (v - max_val).exp();
            }
            let log_sum_exp = sum_exp.ln();
            let out_base = o * reduce_len * inner + i;
            for k in 0..reduce_len {
                let v = read_elem_fast(src_f32, src_bytes, x.dtype, base + k * dim_stride)? as f64;
                let res = if log {
                    ((v - max_val) - log_sum_exp) as f32
                } else {
                    ((v - max_val).exp() / sum_exp) as f32
                };
                let out_pos = out_base + k * inner;
                if x.dtype == DType::F32 {
                    out.as_f32_mut_slice()[out_pos] = res;
                } else {
                    write_float_at(out.as_mut_slice(), x.dtype, out_pos, res)?;
                }
            }
        }
    }

    Ok(out)
}
