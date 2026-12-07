//! CPU axis reductions (`sum`, `mean`, Welford `var`, `max`, `min`, `argmax`, `argmin`, `lp_norm`) and `softmax`/`log_softmax`.

use std::sync::Arc;

use fire_alloc::{CpuSlabPool, PooledCpuBuffer};
use fire_types::{DType, FireError, FireResult, Shape, Strides};

use crate::cpu::{
    ensure_float_dtype, read_f64_at, require_cpu_buf, try_as_f32_slice, write_f64_at,
};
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

/// Validates multi-axis reduction dimensions and computes the output shape.
///
/// `dims.is_empty()` reduces globally across all axes. Rejects out-of-range or duplicate dims.
pub(crate) fn reduce_dims_output_shape(
    shape: &Shape,
    dims: &[usize],
    keepdim: bool,
) -> FireResult<Shape> {
    let rank = shape.rank();
    let mut reduced = vec![false; rank];
    if dims.is_empty() {
        reduced.fill(true);
    } else {
        for &d in dims {
            if d >= rank {
                return Err(FireError::InvalidArgument(format!(
                    "Reduction dimension {d} out of range for shape {shape}"
                )));
            }
            if reduced[d] {
                return Err(FireError::InvalidArgument(format!(
                    "Duplicate reduction dimension {d} for shape {shape}"
                )));
            }
            reduced[d] = true;
        }
    }

    let mut out_dims = Vec::with_capacity(rank);
    for (i, &sz) in shape.dims().iter().enumerate() {
        if reduced[i] {
            if keepdim {
                out_dims.push(1);
            }
        } else {
            out_dims.push(sz);
        }
    }
    Ok(Shape::from(out_dims))
}

/// Computes the number of reduced elements across `dims` (`dims.is_empty()` reduces all axes).
///
/// Caller must validate `dims` first via [`reduce_dims_output_shape`].
pub(crate) fn reduce_dims_count(shape: &Shape, dims: &[usize]) -> usize {
    if dims.is_empty() {
        shape.numel()
    } else {
        dims.iter()
            .fold(1usize, |acc, &d| acc.saturating_mul(shape.dims()[d]))
    }
}

struct MultiAxisPlan {
    out_shape: Shape,
    kept_dims: Vec<usize>,
    kept_strides: Vec<usize>,
    red_dims: Vec<usize>,
    red_strides: Vec<usize>,
    reduce_count: usize,
}

impl MultiAxisPlan {
    fn build(shape: &Shape, strides: &Strides, dims: &[usize], keepdim: bool) -> FireResult<Self> {
        let out_shape = reduce_dims_output_shape(shape, dims, keepdim)?;
        let rank = shape.rank();
        let mut reduced = vec![false; rank];
        if dims.is_empty() {
            reduced.fill(true);
        } else {
            for &d in dims {
                reduced[d] = true;
            }
        }

        let s_dims = shape.dims();
        let s_strides = strides.as_slice();
        let mut kept_dims = Vec::with_capacity(rank);
        let mut kept_strides = Vec::with_capacity(rank);
        let mut red_dims = Vec::with_capacity(rank);
        let mut red_strides = Vec::with_capacity(rank);
        let mut reduce_count = 1usize;

        for axis in 0..rank {
            if reduced[axis] {
                red_dims.push(s_dims[axis]);
                red_strides.push(s_strides[axis]);
                reduce_count = reduce_count.saturating_mul(s_dims[axis]);
            } else {
                kept_dims.push(s_dims[axis]);
                kept_strides.push(s_strides[axis]);
            }
        }

        Ok(Self {
            out_shape,
            kept_dims,
            kept_strides,
            red_dims,
            red_strides,
            reduce_count,
        })
    }

    #[inline]
    fn kept_base(&self, storage_offset: usize, mut out_idx: usize) -> usize {
        let mut pos = storage_offset;
        for d in (0..self.kept_dims.len()).rev() {
            let sz = self.kept_dims[d];
            if sz > 0 {
                let coord = out_idx % sz;
                out_idx /= sz;
                pos += coord * self.kept_strides[d];
            }
        }
        pos
    }

    fn for_each_reduced(
        &self,
        base: usize,
        mut f: impl FnMut(usize) -> FireResult<()>,
    ) -> FireResult<()> {
        if self.reduce_count == 0 {
            return Ok(());
        }
        if self.red_dims.is_empty() {
            return f(base);
        }
        if self.red_dims.len() == 1 {
            let stride = self.red_strides[0];
            for k in 0..self.red_dims[0] {
                f(base + k * stride)?;
            }
            return Ok(());
        }
        let nd = self.red_dims.len();
        let mut coords = vec![0usize; nd];
        let mut offset = base;
        for _ in 0..self.reduce_count {
            f(offset)?;
            for d in (0..nd).rev() {
                if coords[d] + 1 < self.red_dims[d] {
                    coords[d] += 1;
                    offset += self.red_strides[d];
                    break;
                }
                offset -= coords[d] * self.red_strides[d];
                coords[d] = 0;
            }
        }
        Ok(())
    }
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
    if x.dtype == DType::I16 {
        return run_reduce_i16(pool, op, x, dim, keepdim);
    }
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
    let src_f32 = try_as_f32_slice(src_buf, x.dtype);

    for o in 0..outer {
        for i in 0..inner {
            let base = slice_base_offset(x.shape, x.strides, x.offset, dim, o, i);
            let val = reduce_slice(
                op, src_f32, src_bytes, x.dtype, base, dim_stride, reduce_len,
            )?;
            let out_idx = o * inner + i;
            if x.dtype == DType::F32 {
                out.as_f32_mut_slice()[out_idx] = val as f32;
            } else {
                write_f64_at(out.as_mut_slice(), x.dtype, out_idx, val)?;
            }
        }
    }

    Ok((out_shape, out))
}

#[inline]
fn read_i16_at(bytes: &[u8], elem_idx: usize) -> FireResult<i16> {
    let start = elem_idx.checked_mul(2).ok_or_else(|| {
        FireError::OutOfBounds(format!(
            "Reduction I16 index {elem_idx} overflows byte offset"
        ))
    })?;
    let end = start.checked_add(2).ok_or_else(|| {
        FireError::OutOfBounds(format!("Reduction I16 index {elem_idx} overflows byte end"))
    })?;
    if end > bytes.len() {
        return Err(FireError::OutOfBounds(format!(
            "Reduction I16 index {elem_idx} out of bounds for buffer of {} bytes",
            bytes.len()
        )));
    }
    Ok(i16::from_le_bytes([bytes[start], bytes[start + 1]]))
}

#[inline]
fn write_i16_at(bytes: &mut [u8], elem_idx: usize, val: i16) -> FireResult<()> {
    let start = elem_idx.checked_mul(2).ok_or_else(|| {
        FireError::OutOfBounds(format!(
            "Reduction I16 output index {elem_idx} overflows byte offset"
        ))
    })?;
    let end = start.checked_add(2).ok_or_else(|| {
        FireError::OutOfBounds(format!(
            "Reduction I16 output index {elem_idx} overflows byte end"
        ))
    })?;
    if end > bytes.len() {
        return Err(FireError::OutOfBounds(format!(
            "Reduction I16 output index {elem_idx} out of bounds for buffer of {} bytes",
            bytes.len()
        )));
    }
    bytes[start..end].copy_from_slice(&val.to_le_bytes());
    Ok(())
}

fn run_reduce_i16(
    pool: &Arc<CpuSlabPool>,
    op: ReduceOp,
    x: TensorView<'_>,
    dim: usize,
    keepdim: bool,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    if !matches!(op, ReduceOp::Sum | ReduceOp::Max) {
        return Err(FireError::DTypeMismatch(format!(
            "reduce {op:?} requires a floating-point dtype, got {}",
            x.dtype
        )));
    }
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
    let out_bytes = out_numel
        .checked_mul(DType::I16.byte_size())
        .ok_or_else(|| FireError::OutOfBounds("reduce I16 output byte size overflow".into()))?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if out_numel == 0 {
        return Ok((out_shape, out));
    }

    let src_bytes = src_buf.as_slice();
    let dst_bytes = out.as_mut_slice();
    for o in 0..outer {
        for i in 0..inner {
            let base = slice_base_offset(x.shape, x.strides, x.offset, dim, o, i);
            let val = match op {
                ReduceOp::Sum => {
                    let mut acc = 0i64;
                    for k in 0..reduce_len {
                        acc = acc.wrapping_add(i64::from(read_i16_at(
                            src_bytes,
                            base + k * dim_stride,
                        )?));
                    }
                    acc as i16
                }
                ReduceOp::Max => {
                    let mut best = read_i16_at(src_bytes, base)?;
                    for k in 1..reduce_len {
                        let v = read_i16_at(src_bytes, base + k * dim_stride)?;
                        if v > best {
                            best = v;
                        }
                    }
                    best
                }
                ReduceOp::Mean | ReduceOp::Var => {
                    return Err(FireError::DTypeMismatch(format!(
                        "reduce {op:?} requires a floating-point dtype, got {}",
                        x.dtype
                    )));
                }
            };
            write_i16_at(dst_bytes, o * inner + i, val)?;
        }
    }
    Ok((out_shape, out))
}

#[inline]
fn read_elem_f64(
    src_f32: Option<&[f32]>,
    src_bytes: &[u8],
    dtype: DType,
    pos: usize,
) -> FireResult<f64> {
    if let Some(s) = src_f32 {
        s.get(pos).copied().map(f64::from).ok_or_else(|| {
            FireError::OutOfBounds(format!(
                "Reduction index {pos} out of bounds for length {}",
                s.len()
            ))
        })
    } else {
        read_f64_at(src_bytes, dtype, pos)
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
) -> FireResult<f64> {
    match op {
        ReduceOp::Sum => {
            let mut sum = 0.0f64;
            for k in 0..reduce_len {
                sum += read_elem_f64(src_f32, src_bytes, dtype, base + k * dim_stride)?;
            }
            Ok(sum)
        }
        ReduceOp::Mean => {
            if reduce_len == 0 {
                return Ok(f64::NAN);
            }
            let mut sum = 0.0f64;
            for k in 0..reduce_len {
                sum += read_elem_f64(src_f32, src_bytes, dtype, base + k * dim_stride)?;
            }
            Ok(sum / reduce_len as f64)
        }
        ReduceOp::Var => {
            if reduce_len == 0 {
                return Ok(f64::NAN);
            }
            // Welford online population variance (unbiased = false, matching PyTorch var(unbiased=False)).
            let mut count = 0.0f64;
            let mut mean = 0.0f64;
            let mut m2 = 0.0f64;
            for k in 0..reduce_len {
                let v = read_elem_f64(src_f32, src_bytes, dtype, base + k * dim_stride)?;
                count += 1.0;
                let delta = v - mean;
                mean += delta / count;
                let delta2 = v - mean;
                m2 += delta * delta2;
            }
            Ok(m2 / count)
        }
        ReduceOp::Max => {
            let mut best = read_elem_f64(src_f32, src_bytes, dtype, base)?;
            for k in 1..reduce_len {
                let v = read_elem_f64(src_f32, src_bytes, dtype, base + k * dim_stride)?;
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
    if x.dtype != DType::I16 {
        ensure_float_dtype(x.dtype, "argmax")?;
    }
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
    let dst = out.as_i32_mut_slice();

    if x.dtype == DType::I16 {
        for o in 0..outer {
            for i in 0..inner {
                let base = slice_base_offset(x.shape, x.strides, x.offset, dim, o, i);
                let mut best_idx = 0usize;
                let mut best_val = read_i16_at(src_bytes, base)?;
                for k in 1..reduce_len {
                    let v = read_i16_at(src_bytes, base + k * dim_stride)?;
                    if v > best_val {
                        best_val = v;
                        best_idx = k;
                    }
                }
                dst[o * inner + i] = best_idx as i32;
            }
        }
        return Ok((out_shape, out));
    }

    let src_f32 = try_as_f32_slice(src_buf, x.dtype);

    for o in 0..outer {
        for i in 0..inner {
            let base = slice_base_offset(x.shape, x.strides, x.offset, dim, o, i);
            let mut best_idx = 0usize;
            let mut best_val = read_elem_f64(src_f32, src_bytes, x.dtype, base)?;
            if !best_val.is_nan() {
                for k in 1..reduce_len {
                    let v = read_elem_f64(src_f32, src_bytes, x.dtype, base + k * dim_stride)?;
                    if v.is_nan() {
                        best_idx = k;
                        break;
                    }
                    if v > best_val {
                        best_val = v;
                        best_idx = k;
                    }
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
    let src_f32 = try_as_f32_slice(src_buf, x.dtype);

    for o in 0..outer {
        for i in 0..inner {
            let base = slice_base_offset(x.shape, x.strides, x.offset, dim, o, i);
            let mut max_val = f64::NEG_INFINITY;
            for k in 0..reduce_len {
                let v = read_elem_f64(src_f32, src_bytes, x.dtype, base + k * dim_stride)?;
                if v > max_val {
                    max_val = v;
                }
            }
            let mut sum_exp = 0.0f64;
            for k in 0..reduce_len {
                let v = read_elem_f64(src_f32, src_bytes, x.dtype, base + k * dim_stride)?;
                sum_exp += (v - max_val).exp();
            }
            let log_sum_exp = sum_exp.ln();
            let out_base = o * reduce_len * inner + i;
            for k in 0..reduce_len {
                let v = read_elem_f64(src_f32, src_bytes, x.dtype, base + k * dim_stride)?;
                let res = if log {
                    (v - max_val) - log_sum_exp
                } else {
                    (v - max_val).exp() / sum_exp
                };
                let out_pos = out_base + k * inner;
                if x.dtype == DType::F32 {
                    out.as_f32_mut_slice()[out_pos] = res as f32;
                } else {
                    write_f64_at(out.as_mut_slice(), x.dtype, out_pos, res)?;
                }
            }
        }
    }

    Ok(out)
}

/// Executes multi-axis or global reduction (`dims.is_empty()` reduces all axes).
pub(crate) fn run_reduce_dims(
    pool: &Arc<CpuSlabPool>,
    op: ReduceOp,
    x: TensorView<'_>,
    dims: &[usize],
    keepdim: bool,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    if x.dtype == DType::I16 {
        if !matches!(op, ReduceOp::Sum | ReduceOp::Max) {
            return Err(FireError::DTypeMismatch(format!(
                "reduce_dims {op:?} requires a floating-point dtype, got {}",
                x.dtype
            )));
        }
        let plan = MultiAxisPlan::build(x.shape, x.strides, dims, keepdim)?;
        if plan.reduce_count == 0 && matches!(op, ReduceOp::Max) {
            return Err(FireError::InvalidArgument(
                "Cannot compute max over an empty dimension".into(),
            ));
        }
        let src_buf = require_cpu_buf(&x)?;
        let out_numel = plan.out_shape.numel();
        let out_bytes = out_numel
            .checked_mul(DType::I16.byte_size())
            .ok_or_else(|| {
                FireError::OutOfBounds("reduce_dims I16 output byte size overflow".into())
            })?;
        let mut out = pool.alloc_zeroed(out_bytes)?;
        if out_numel == 0 {
            return Ok((plan.out_shape, out));
        }
        let src_bytes = src_buf.as_slice();
        let dst_bytes = out.as_mut_slice();
        for out_idx in 0..out_numel {
            let base = plan.kept_base(x.offset, out_idx);
            let val = match op {
                ReduceOp::Sum => {
                    let mut sum = 0i64;
                    plan.for_each_reduced(base, |pos| {
                        sum = sum.wrapping_add(i64::from(read_i16_at(src_bytes, pos)?));
                        Ok(())
                    })?;
                    sum as i16
                }
                ReduceOp::Max => {
                    let mut has_val = false;
                    let mut best = i16::MIN;
                    plan.for_each_reduced(base, |pos| {
                        let v = read_i16_at(src_bytes, pos)?;
                        if !has_val || v > best {
                            best = v;
                            has_val = true;
                        }
                        Ok(())
                    })?;
                    best
                }
                ReduceOp::Mean | ReduceOp::Var => {
                    return Err(FireError::DTypeMismatch(format!(
                        "reduce_dims {op:?} requires a floating-point dtype, got {}",
                        x.dtype
                    )));
                }
            };
            write_i16_at(dst_bytes, out_idx, val)?;
        }
        return Ok((plan.out_shape, out));
    }
    ensure_float_dtype(x.dtype, "reduce_dims")?;
    let plan = MultiAxisPlan::build(x.shape, x.strides, dims, keepdim)?;
    if plan.reduce_count == 0 && matches!(op, ReduceOp::Max) {
        return Err(FireError::InvalidArgument(
            "Cannot compute max over an empty dimension".into(),
        ));
    }
    let src_buf = require_cpu_buf(&x)?;
    let out_numel = plan.out_shape.numel();
    let mut out = pool.alloc_zeroed(out_numel * x.dtype.byte_size())?;
    if out_numel == 0 {
        return Ok((plan.out_shape, out));
    }

    let src_bytes = src_buf.as_slice();
    let src_f32 = try_as_f32_slice(src_buf, x.dtype);

    for out_idx in 0..out_numel {
        let base = plan.kept_base(x.offset, out_idx);
        let val = match op {
            ReduceOp::Sum => {
                let mut sum = 0.0f64;
                plan.for_each_reduced(base, |pos| {
                    sum += read_elem_f64(src_f32, src_bytes, x.dtype, pos)?;
                    Ok(())
                })?;
                sum
            }
            ReduceOp::Mean => {
                if plan.reduce_count == 0 {
                    f64::NAN
                } else {
                    let mut sum = 0.0f64;
                    plan.for_each_reduced(base, |pos| {
                        sum += read_elem_f64(src_f32, src_bytes, x.dtype, pos)?;
                        Ok(())
                    })?;
                    sum / plan.reduce_count as f64
                }
            }
            ReduceOp::Var => {
                if plan.reduce_count == 0 {
                    f64::NAN
                } else {
                    let mut count = 0.0f64;
                    let mut mean = 0.0f64;
                    let mut m2 = 0.0f64;
                    plan.for_each_reduced(base, |pos| {
                        let v = read_elem_f64(src_f32, src_bytes, x.dtype, pos)?;
                        count += 1.0;
                        let delta = v - mean;
                        mean += delta / count;
                        let delta2 = v - mean;
                        m2 += delta * delta2;
                        Ok(())
                    })?;
                    m2 / count
                }
            }
            ReduceOp::Max => {
                let mut has_val = false;
                let mut best = f64::NEG_INFINITY;
                plan.for_each_reduced(base, |pos| {
                    let v = read_elem_f64(src_f32, src_bytes, x.dtype, pos)?;
                    if !has_val {
                        best = v;
                        has_val = true;
                    } else if v.is_nan() || (!best.is_nan() && v > best) {
                        best = v;
                    }
                    Ok(())
                })?;
                best
            }
        };

        if x.dtype == DType::F32 {
            out.as_f32_mut_slice()[out_idx] = val as f32;
        } else {
            write_f64_at(out.as_mut_slice(), x.dtype, out_idx, val)?;
        }
    }

    Ok((plan.out_shape, out))
}

/// Computes Welford multi-axis or global variance with Bessel `correction` matching `torch.var`.
pub(crate) fn run_var_ext(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    dims: &[usize],
    correction: usize,
    keepdim: bool,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    ensure_float_dtype(x.dtype, "var_ext")?;
    let plan = MultiAxisPlan::build(x.shape, x.strides, dims, keepdim)?;
    let src_buf = require_cpu_buf(&x)?;
    let out_numel = plan.out_shape.numel();
    let mut out = pool.alloc_zeroed(out_numel * x.dtype.byte_size())?;
    if out_numel == 0 {
        return Ok((plan.out_shape, out));
    }

    let src_bytes = src_buf.as_slice();
    let src_f32 = try_as_f32_slice(src_buf, x.dtype);

    for out_idx in 0..out_numel {
        let val = if plan.reduce_count <= correction {
            f64::NAN
        } else {
            let base = plan.kept_base(x.offset, out_idx);
            let mut count = 0.0f64;
            let mut mean = 0.0f64;
            let mut m2 = 0.0f64;
            plan.for_each_reduced(base, |pos| {
                let v = read_elem_f64(src_f32, src_bytes, x.dtype, pos)?;
                count += 1.0;
                let delta = v - mean;
                mean += delta / count;
                let delta2 = v - mean;
                m2 += delta * delta2;
                Ok(())
            })?;
            m2 / (plan.reduce_count - correction) as f64
        };

        if x.dtype == DType::F32 {
            out.as_f32_mut_slice()[out_idx] = val as f32;
        } else {
            write_f64_at(out.as_mut_slice(), x.dtype, out_idx, val)?;
        }
    }

    Ok((plan.out_shape, out))
}

/// Computes `min(dim)` returning `(shape, values, i32_indices)` with first-occurrence tie-break
/// and NaN propagation matching PyTorch `Tensor.min(dim)`.
pub(crate) fn run_min_dim(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    dim: usize,
    keepdim: bool,
) -> FireResult<(Shape, PooledCpuBuffer, PooledCpuBuffer)> {
    if x.dtype != DType::I16 {
        ensure_float_dtype(x.dtype, "min_dim")?;
    }
    let out_shape = reduce_output_shape(x.shape, dim, keepdim)?;
    let src_buf = require_cpu_buf(&x)?;

    let dims = x.shape.dims();
    let outer: usize = dims[..dim].iter().product();
    let reduce_len = dims[dim];
    let inner: usize = dims[dim + 1..].iter().product();
    let dim_stride = x.strides.as_slice()[dim];

    if reduce_len == 0 {
        return Err(FireError::InvalidArgument(
            "Cannot compute min over an empty dimension".into(),
        ));
    }

    let out_numel = out_shape.numel();
    let mut vals = pool.alloc_zeroed(out_numel * x.dtype.byte_size())?;
    let mut idxs = pool.alloc_zeroed(out_numel * DType::I32.byte_size())?;
    if out_numel == 0 {
        return Ok((out_shape, vals, idxs));
    }

    let src_bytes = src_buf.as_slice();
    if x.dtype == DType::I16 {
        let val_bytes = vals.as_mut_slice();
        let idx_dst = idxs.as_i32_mut_slice();
        for o in 0..outer {
            for i in 0..inner {
                let base = slice_base_offset(x.shape, x.strides, x.offset, dim, o, i);
                let mut best_idx = 0usize;
                let mut best_val = read_i16_at(src_bytes, base)?;
                for k in 1..reduce_len {
                    let v = read_i16_at(src_bytes, base + k * dim_stride)?;
                    if v < best_val {
                        best_val = v;
                        best_idx = k;
                    }
                }
                let out_idx = o * inner + i;
                write_i16_at(val_bytes, out_idx, best_val)?;
                idx_dst[out_idx] = best_idx as i32;
            }
        }
        return Ok((out_shape, vals, idxs));
    }

    let src_f32 = try_as_f32_slice(src_buf, x.dtype);

    for o in 0..outer {
        for i in 0..inner {
            let base = slice_base_offset(x.shape, x.strides, x.offset, dim, o, i);
            let mut best_idx = 0usize;
            let mut best_val = read_elem_f64(src_f32, src_bytes, x.dtype, base)?;
            if !best_val.is_nan() {
                for k in 1..reduce_len {
                    let v = read_elem_f64(src_f32, src_bytes, x.dtype, base + k * dim_stride)?;
                    if v.is_nan() {
                        best_val = v;
                        best_idx = k;
                        break;
                    }
                    if v < best_val {
                        best_val = v;
                        best_idx = k;
                    }
                }
            }
            let out_idx = o * inner + i;
            if x.dtype == DType::F32 {
                vals.as_f32_mut_slice()[out_idx] = best_val as f32;
            } else {
                write_f64_at(vals.as_mut_slice(), x.dtype, out_idx, best_val)?;
            }
            idxs.as_i32_mut_slice()[out_idx] = best_idx as i32;
        }
    }

    Ok((out_shape, vals, idxs))
}

/// Computes `max(dim)` returning `(shape, values, i32_indices)` with first-occurrence tie-break
/// and NaN propagation matching PyTorch `Tensor.max(dim)`.
pub(crate) fn run_max_dim(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    dim: usize,
    keepdim: bool,
) -> FireResult<(Shape, PooledCpuBuffer, PooledCpuBuffer)> {
    if x.dtype != DType::I16 {
        ensure_float_dtype(x.dtype, "max_dim")?;
    }
    let out_shape = reduce_output_shape(x.shape, dim, keepdim)?;
    let src_buf = require_cpu_buf(&x)?;

    let dims = x.shape.dims();
    let outer: usize = dims[..dim].iter().product();
    let reduce_len = dims[dim];
    let inner: usize = dims[dim + 1..].iter().product();
    let dim_stride = x.strides.as_slice()[dim];

    if reduce_len == 0 {
        return Err(FireError::InvalidArgument(
            "Cannot compute max over an empty dimension".into(),
        ));
    }

    let out_numel = out_shape.numel();
    let mut vals = pool.alloc_zeroed(out_numel * x.dtype.byte_size())?;
    let mut idxs = pool.alloc_zeroed(out_numel * DType::I32.byte_size())?;
    if out_numel == 0 {
        return Ok((out_shape, vals, idxs));
    }

    let src_bytes = src_buf.as_slice();
    if x.dtype == DType::I16 {
        let val_bytes = vals.as_mut_slice();
        let idx_dst = idxs.as_i32_mut_slice();
        for o in 0..outer {
            for i in 0..inner {
                let base = slice_base_offset(x.shape, x.strides, x.offset, dim, o, i);
                let mut best_idx = 0usize;
                let mut best_val = read_i16_at(src_bytes, base)?;
                for k in 1..reduce_len {
                    let v = read_i16_at(src_bytes, base + k * dim_stride)?;
                    if v > best_val {
                        best_val = v;
                        best_idx = k;
                    }
                }
                let out_idx = o * inner + i;
                write_i16_at(val_bytes, out_idx, best_val)?;
                idx_dst[out_idx] = best_idx as i32;
            }
        }
        return Ok((out_shape, vals, idxs));
    }

    let src_f32 = try_as_f32_slice(src_buf, x.dtype);

    for o in 0..outer {
        for i in 0..inner {
            let base = slice_base_offset(x.shape, x.strides, x.offset, dim, o, i);
            let mut best_idx = 0usize;
            let mut best_val = read_elem_f64(src_f32, src_bytes, x.dtype, base)?;
            if !best_val.is_nan() {
                for k in 1..reduce_len {
                    let v = read_elem_f64(src_f32, src_bytes, x.dtype, base + k * dim_stride)?;
                    if v.is_nan() {
                        best_val = v;
                        best_idx = k;
                        break;
                    }
                    if v > best_val {
                        best_val = v;
                        best_idx = k;
                    }
                }
            }
            let out_idx = o * inner + i;
            if x.dtype == DType::F32 {
                vals.as_f32_mut_slice()[out_idx] = best_val as f32;
            } else {
                write_f64_at(vals.as_mut_slice(), x.dtype, out_idx, best_val)?;
            }
            idxs.as_i32_mut_slice()[out_idx] = best_idx as i32;
        }
    }

    Ok((out_shape, vals, idxs))
}

/// Computes `argmin` along `dim`, producing a compact `DType::I32` index buffer with
/// first-occurrence tie-break and NaN propagation matching PyTorch `torch.argmin`.
pub(crate) fn run_argmin(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    dim: usize,
    keepdim: bool,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    if x.dtype != DType::I16 {
        ensure_float_dtype(x.dtype, "argmin")?;
    }
    let out_shape = reduce_output_shape(x.shape, dim, keepdim)?;
    let src_buf = require_cpu_buf(&x)?;

    let dims = x.shape.dims();
    let outer: usize = dims[..dim].iter().product();
    let reduce_len = dims[dim];
    let inner: usize = dims[dim + 1..].iter().product();
    let dim_stride = x.strides.as_slice()[dim];

    if reduce_len == 0 {
        return Err(FireError::InvalidArgument(
            "Cannot compute argmin over an empty dimension".into(),
        ));
    }

    let out_numel = out_shape.numel();
    let mut out = pool.alloc_zeroed(out_numel * DType::I32.byte_size())?;
    if out_numel == 0 {
        return Ok((out_shape, out));
    }

    let src_bytes = src_buf.as_slice();
    let dst = out.as_i32_mut_slice();

    if x.dtype == DType::I16 {
        for o in 0..outer {
            for i in 0..inner {
                let base = slice_base_offset(x.shape, x.strides, x.offset, dim, o, i);
                let mut best_idx = 0usize;
                let mut best_val = read_i16_at(src_bytes, base)?;
                for k in 1..reduce_len {
                    let v = read_i16_at(src_bytes, base + k * dim_stride)?;
                    if v < best_val {
                        best_val = v;
                        best_idx = k;
                    }
                }
                dst[o * inner + i] = best_idx as i32;
            }
        }
        return Ok((out_shape, out));
    }

    let src_f32 = try_as_f32_slice(src_buf, x.dtype);

    for o in 0..outer {
        for i in 0..inner {
            let base = slice_base_offset(x.shape, x.strides, x.offset, dim, o, i);
            let mut best_idx = 0usize;
            let mut best_val = read_elem_f64(src_f32, src_bytes, x.dtype, base)?;
            if !best_val.is_nan() {
                for k in 1..reduce_len {
                    let v = read_elem_f64(src_f32, src_bytes, x.dtype, base + k * dim_stride)?;
                    if v.is_nan() {
                        best_idx = k;
                        break;
                    }
                    if v < best_val {
                        best_val = v;
                        best_idx = k;
                    }
                }
            }
            dst[o * inner + i] = best_idx as i32;
        }
    }

    Ok((out_shape, out))
}

/// Computes multi-axis or global Lp vector norm matching `torch.linalg.vector_norm`.
///
/// Supports `ord` = `2.0`, `1.0`, `0.0`, `f64::INFINITY`, `f64::NEG_INFINITY`, and general finite `p`.
pub(crate) fn run_lp_norm(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    ord: f64,
    dims: &[usize],
    keepdim: bool,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    ensure_float_dtype(x.dtype, "lp_norm")?;
    let plan = MultiAxisPlan::build(x.shape, x.strides, dims, keepdim)?;
    if plan.reduce_count == 0 && (ord < 0.0 || ord == f64::INFINITY) {
        return Err(FireError::InvalidArgument(format!(
            "linalg.vector_norm cannot compute the {ord} norm over an empty dimension"
        )));
    }

    let src_buf = require_cpu_buf(&x)?;
    let out_numel = plan.out_shape.numel();
    let mut out = pool.alloc_zeroed(out_numel * x.dtype.byte_size())?;
    if out_numel == 0 {
        return Ok((plan.out_shape, out));
    }

    let src_bytes = src_buf.as_slice();
    let src_f32 = try_as_f32_slice(src_buf, x.dtype);

    for out_idx in 0..out_numel {
        let base = plan.kept_base(x.offset, out_idx);
        let val = if plan.reduce_count == 0 {
            0.0f64
        } else if ord == 2.0 {
            let mut acc = 0.0f64;
            plan.for_each_reduced(base, |pos| {
                let v = read_elem_f64(src_f32, src_bytes, x.dtype, pos)?;
                acc += v * v;
                Ok(())
            })?;
            acc.sqrt()
        } else if ord == 1.0 {
            let mut acc = 0.0f64;
            plan.for_each_reduced(base, |pos| {
                let v = read_elem_f64(src_f32, src_bytes, x.dtype, pos)?;
                acc += v.abs();
                Ok(())
            })?;
            acc
        } else if ord == 0.0 {
            let mut acc = 0.0f64;
            plan.for_each_reduced(base, |pos| {
                let v = read_elem_f64(src_f32, src_bytes, x.dtype, pos)?;
                if v != 0.0 {
                    acc += 1.0;
                }
                Ok(())
            })?;
            acc
        } else if ord == f64::INFINITY {
            let mut acc = 0.0f64;
            plan.for_each_reduced(base, |pos| {
                let a = read_elem_f64(src_f32, src_bytes, x.dtype, pos)?.abs();
                if a.is_nan() || (!acc.is_nan() && a > acc) {
                    acc = a;
                }
                Ok(())
            })?;
            acc
        } else if ord == f64::NEG_INFINITY {
            let mut acc = f64::INFINITY;
            plan.for_each_reduced(base, |pos| {
                let a = read_elem_f64(src_f32, src_bytes, x.dtype, pos)?.abs();
                if a.is_nan() || (!acc.is_nan() && a < acc) {
                    acc = a;
                }
                Ok(())
            })?;
            acc
        } else if ord.is_nan() {
            f64::NAN
        } else {
            let mut acc = 0.0f64;
            plan.for_each_reduced(base, |pos| {
                let v = read_elem_f64(src_f32, src_bytes, x.dtype, pos)?;
                acc += v.abs().powf(ord);
                Ok(())
            })?;
            acc.powf(1.0 / ord)
        };

        if x.dtype == DType::F32 {
            out.as_f32_mut_slice()[out_idx] = val as f32;
        } else {
            write_f64_at(out.as_mut_slice(), x.dtype, out_idx, val)?;
        }
    }

    Ok((plan.out_shape, out))
}
