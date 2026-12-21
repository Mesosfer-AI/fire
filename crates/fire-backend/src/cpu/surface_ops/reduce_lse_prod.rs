use std::sync::Arc;

use fire_alloc::{CpuSlabPool, PooledCpuBuffer};
use fire_types::{DType, FireError, FireResult, Shape};

use crate::cpu::reduce::reduce_output_shape;
use crate::cpu::{ensure_float_dtype, read_f64_at, require_cpu_buf, write_f64_at};
use crate::dispatch_surface::axis_layout;
use crate::TensorView;

use super::{
    checked_axis_offset, checked_out_bytes, read_complex_at, read_i128_at, slice_base_offset,
    validate_view_strides, view_elem_offset, write_i128_at,
};

#[inline]
fn ensure_real_scalar_dtype(dtype: DType, op: &str) -> FireResult<()> {
    if dtype.is_floating_point() || dtype.is_integer() || dtype == DType::Bool {
        Ok(())
    } else {
        Err(FireError::DTypeMismatch(format!(
            "{op} requires a real numeric or Bool dtype, got {dtype}"
        )))
    }
}

#[inline]
fn is_nonzero_at(bytes: &[u8], dtype: DType, elem_idx: usize, op: &str) -> FireResult<bool> {
    match dtype {
        DType::F64 | DType::F32 | DType::F16 | DType::BF16 | DType::F8E4M3Fn | DType::F8E5M2 => {
            Ok(read_f64_at(bytes, dtype, elem_idx)? != 0.0)
        }
        DType::I64
        | DType::I32
        | DType::I16
        | DType::I8
        | DType::U64
        | DType::U32
        | DType::U16
        | DType::U8
        | DType::Bool => Ok(read_i128_at(bytes, dtype, elem_idx, op)? != 0),
        DType::Complex64 | DType::Complex128 => {
            let z = read_complex_at(bytes, dtype, elem_idx, op)?;
            Ok(z.re != 0.0 || z.im != 0.0)
        }
    }
}

#[inline]
fn validate_reduced_view_shape(
    view_shape: &Shape,
    x_shape: &Shape,
    dim: usize,
    role: &str,
    op: &str,
) -> FireResult<()> {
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

/// Computes `log(sum(exp(x), dim))` along `dim` in `f64` precision with max-shift stability,
/// NaN propagation, `-inf` on empty reduction axes, and `+/-inf` parity matching `torch.logsumexp`.
pub fn run_logsumexp(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    dim: usize,
    keepdim: bool,
) -> FireResult<PooledCpuBuffer> {
    ensure_float_dtype(x.dtype, "logsumexp")?;
    validate_view_strides(&x, "logsumexp")?;
    let out_shape = reduce_output_shape(x.shape, dim, keepdim)?;
    let src_buf = require_cpu_buf(&x)?;

    let out_numel = out_shape.checked_numel()?;
    let out_bytes = checked_out_bytes(out_numel, x.dtype, "logsumexp")?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if out_numel == 0 {
        return Ok(out);
    }

    let (outer, axis_len, inner) = axis_layout(x.shape, dim)?;
    let dst = out.as_mut_slice();
    if axis_len == 0 {
        for idx in 0..out_numel {
            write_f64_at(dst, x.dtype, idx, f64::NEG_INFINITY)?;
        }
        return Ok(out);
    }
    let axis_stride = x.strides.as_slice()[dim];
    let src = src_buf.as_slice();

    for o in 0..outer {
        for i in 0..inner {
            let base = slice_base_offset(x.shape, x.strides, x.offset, dim, o, i, "logsumexp")?;
            let mut max_val = read_f64_at(src, x.dtype, base)?;
            for k in 1..axis_len {
                let off = checked_axis_offset(base, k, axis_stride, "logsumexp")?;
                let v = read_f64_at(src, x.dtype, off)?;
                if v.is_nan() || max_val.is_nan() {
                    max_val = f64::NAN;
                } else if v > max_val {
                    max_val = v;
                }
            }
            let res = if max_val.is_nan() || max_val.is_infinite() {
                max_val
            } else {
                let mut sum_exp = 0.0f64;
                for k in 0..axis_len {
                    let off = checked_axis_offset(base, k, axis_stride, "logsumexp")?;
                    let v = read_f64_at(src, x.dtype, off)?;
                    sum_exp += (v - max_val).exp();
                }
                max_val + sum_exp.ln()
            };
            let out_idx = o * inner + i;
            write_f64_at(dst, x.dtype, out_idx, res)?;
        }
    }
    Ok(out)
}

fn run_amax_amin_impl(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    dim: usize,
    keepdim: bool,
    is_max: bool,
) -> FireResult<PooledCpuBuffer> {
    let op = if is_max { "amax" } else { "amin" };
    ensure_real_scalar_dtype(x.dtype, op)?;
    validate_view_strides(&x, op)?;
    let out_shape = reduce_output_shape(x.shape, dim, keepdim)?;
    let src_buf = require_cpu_buf(&x)?;

    if x.shape.dims()[dim] == 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op}: expected reduction dim {dim} to have non-zero size for shape {}",
            x.shape
        )));
    }

    let out_numel = out_shape.checked_numel()?;
    let out_bytes = checked_out_bytes(out_numel, x.dtype, op)?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if out_numel == 0 {
        return Ok(out);
    }

    let (outer, axis_len, inner) = axis_layout(x.shape, dim)?;
    let axis_stride = x.strides.as_slice()[dim];

    let src = src_buf.as_slice();
    let dst = out.as_mut_slice();

    if x.dtype.is_floating_point() {
        for o in 0..outer {
            for i in 0..inner {
                let base = slice_base_offset(x.shape, x.strides, x.offset, dim, o, i, op)?;
                let mut acc = read_f64_at(src, x.dtype, base)?;
                for k in 1..axis_len {
                    let off = checked_axis_offset(base, k, axis_stride, op)?;
                    let v = read_f64_at(src, x.dtype, off)?;
                    if v.is_nan() || acc.is_nan() {
                        acc = f64::NAN;
                    } else {
                        let replace = if is_max {
                            v > acc
                                || (v == 0.0
                                    && acc == 0.0
                                    && !v.is_sign_negative()
                                    && acc.is_sign_negative())
                        } else {
                            v < acc
                                || (v == 0.0
                                    && acc == 0.0
                                    && v.is_sign_negative()
                                    && !acc.is_sign_negative())
                        };
                        if replace {
                            acc = v;
                        }
                    }
                }
                write_f64_at(dst, x.dtype, o * inner + i, acc)?;
            }
        }
    } else {
        for o in 0..outer {
            for i in 0..inner {
                let base = slice_base_offset(x.shape, x.strides, x.offset, dim, o, i, op)?;
                let mut acc = read_i128_at(src, x.dtype, base, op)?;
                for k in 1..axis_len {
                    let off = checked_axis_offset(base, k, axis_stride, op)?;
                    let v = read_i128_at(src, x.dtype, off, op)?;
                    if (is_max && v > acc) || (!is_max && v < acc) {
                        acc = v;
                    }
                }
                write_i128_at(dst, x.dtype, o * inner + i, acc, op)?;
            }
        }
    }
    Ok(out)
}

/// Computes the NaN-propagating maximum along `dim` for real numeric and `Bool` tensors.
pub fn run_amax(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    dim: usize,
    keepdim: bool,
) -> FireResult<PooledCpuBuffer> {
    run_amax_amin_impl(pool, x, dim, keepdim, true)
}

/// Computes the NaN-propagating minimum along `dim` for real numeric and `Bool` tensors.
pub fn run_amin(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    dim: usize,
    keepdim: bool,
) -> FireResult<PooledCpuBuffer> {
    run_amax_amin_impl(pool, x, dim, keepdim, false)
}

/// Computes the exact tie-splitting backward gradient for `amax` and `amin` along `dim`.
///
/// Matches PyTorch `value_selecting_reduction_backward`: when `y` is `NaN` or `tie_count == 0`,
/// fills the entire reduced slice with `NaN` (even when `grad_out == 0.0`); otherwise writes
/// `share = grad_out / tie_count` to extrema (`x == y`) and `0.0 * share` to non-extrema.
/// Both `y` and `grad_out` may have either `keepdim=true` or `keepdim=false` shapes.
pub fn run_amax_amin_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    y: TensorView<'_>,
    dim: usize,
) -> FireResult<PooledCpuBuffer> {
    ensure_float_dtype(x.dtype, "amax_amin_backward")?;
    if grad_out.dtype != x.dtype || y.dtype != x.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "amax_amin_backward dtype mismatch: grad_out={}, x={}, y={}",
            grad_out.dtype, x.dtype, y.dtype
        )));
    }
    validate_view_strides(&x, "amax_amin_backward")?;
    validate_view_strides(&y, "amax_amin_backward")?;
    validate_view_strides(&grad_out, "amax_amin_backward")?;
    validate_reduced_view_shape(y.shape, x.shape, dim, "y", "amax_amin_backward")?;
    validate_reduced_view_shape(
        grad_out.shape,
        x.shape,
        dim,
        "grad_out",
        "amax_amin_backward",
    )?;

    if x.shape.dims()[dim] == 0 {
        return Err(FireError::InvalidArgument(format!(
            "amax_amin_backward: expected reduction dim {dim} to have non-zero size for shape {}",
            x.shape
        )));
    }

    let g_buf = require_cpu_buf(&grad_out)?;
    let x_buf = require_cpu_buf(&x)?;
    let y_buf = require_cpu_buf(&y)?;

    let out_numel = x.shape.checked_numel()?;
    let out_bytes = checked_out_bytes(out_numel, x.dtype, "amax_amin_backward")?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if out_numel == 0 {
        return Ok(out);
    }

    let (outer, axis_len, inner) = axis_layout(x.shape, dim)?;
    let axis_stride = x.strides.as_slice()[dim];

    let g_bytes = g_buf.as_slice();
    let x_bytes = x_buf.as_slice();
    let y_bytes = y_buf.as_slice();
    let dst = out.as_mut_slice();
    let mut slice_vals = vec![0.0f64; axis_len];

    for o in 0..outer {
        for i in 0..inner {
            let out_idx = o * inner + i;
            let y_val = read_f64_at(
                y_bytes,
                y.dtype,
                view_elem_offset(&y, out_idx, "amax_amin_backward")?,
            )?;
            let g_val = read_f64_at(
                g_bytes,
                grad_out.dtype,
                view_elem_offset(&grad_out, out_idx, "amax_amin_backward")?,
            )?;
            let base = slice_base_offset(
                x.shape,
                x.strides,
                x.offset,
                dim,
                o,
                i,
                "amax_amin_backward",
            )?;

            for (k, slot) in slice_vals.iter_mut().enumerate() {
                let off = checked_axis_offset(base, k, axis_stride, "amax_amin_backward")?;
                *slot = read_f64_at(x_bytes, x.dtype, off)?;
            }

            let mut tie_count = 0usize;
            if !y_val.is_nan() {
                for &xv in &slice_vals {
                    if xv == y_val {
                        tie_count += 1;
                    }
                }
            }

            if y_val.is_nan() || tie_count == 0 {
                for k in 0..axis_len {
                    let dst_flat = (o * axis_len + k) * inner + i;
                    write_f64_at(dst, x.dtype, dst_flat, f64::NAN)?;
                }
            } else {
                let share = g_val / (tie_count as f64);
                let non_tie = 0.0f64 * share;
                for (k, &xv) in slice_vals.iter().enumerate() {
                    let dst_flat = (o * axis_len + k) * inner + i;
                    let val = if xv == y_val { share } else { non_tie };
                    write_f64_at(dst, x.dtype, dst_flat, val)?;
                }
            }
        }
    }
    Ok(out)
}

/// Computes the product of elements along `dim` for real numeric and `Bool` tensors.
///
/// An empty reduction dimension (`x.shape.dims()[dim] == 0`) yields the multiplicative identity
/// (`1` / `1.0` / `true`), matching `torch.prod`.
pub fn run_prod(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    dim: usize,
    keepdim: bool,
) -> FireResult<PooledCpuBuffer> {
    ensure_real_scalar_dtype(x.dtype, "prod")?;
    validate_view_strides(&x, "prod")?;
    let out_shape = reduce_output_shape(x.shape, dim, keepdim)?;
    let src_buf = require_cpu_buf(&x)?;

    let out_numel = out_shape.checked_numel()?;
    let out_bytes = checked_out_bytes(out_numel, x.dtype, "prod")?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if out_numel == 0 {
        return Ok(out);
    }

    let (outer, axis_len, inner) = axis_layout(x.shape, dim)?;
    let dst = out.as_mut_slice();
    if axis_len == 0 {
        if x.dtype.is_floating_point() {
            for idx in 0..out_numel {
                write_f64_at(dst, x.dtype, idx, 1.0)?;
            }
        } else {
            for idx in 0..out_numel {
                write_i128_at(dst, x.dtype, idx, 1, "prod")?;
            }
        }
        return Ok(out);
    }
    let axis_stride = x.strides.as_slice()[dim];
    let src = src_buf.as_slice();

    if x.dtype.is_floating_point() {
        for o in 0..outer {
            for i in 0..inner {
                let base = slice_base_offset(x.shape, x.strides, x.offset, dim, o, i, "prod")?;
                let mut acc = 1.0f64;
                for k in 0..axis_len {
                    let off = checked_axis_offset(base, k, axis_stride, "prod")?;
                    acc *= read_f64_at(src, x.dtype, off)?;
                }
                write_f64_at(dst, x.dtype, o * inner + i, acc)?;
            }
        }
    } else if x.dtype == DType::Bool {
        for o in 0..outer {
            for i in 0..inner {
                let base = slice_base_offset(x.shape, x.strides, x.offset, dim, o, i, "prod")?;
                let mut acc = 1i128;
                for k in 0..axis_len {
                    let off = checked_axis_offset(base, k, axis_stride, "prod")?;
                    acc &= i128::from(read_i128_at(src, DType::Bool, off, "prod")? != 0);
                }
                write_i128_at(dst, DType::Bool, o * inner + i, acc, "prod")?;
            }
        }
    } else {
        for o in 0..outer {
            for i in 0..inner {
                let base = slice_base_offset(x.shape, x.strides, x.offset, dim, o, i, "prod")?;
                let mut acc = 1i128;
                for k in 0..axis_len {
                    let off = checked_axis_offset(base, k, axis_stride, "prod")?;
                    let v = read_i128_at(src, x.dtype, off, "prod")?;
                    acc = acc.wrapping_mul(v);
                }
                write_i128_at(dst, x.dtype, o * inner + i, acc, "prod")?;
            }
        }
    }
    Ok(out)
}

/// Computes the division-free backward gradient for `prod` along `dim` using prefix-suffix
/// products in `f64`, remaining exact with zero, one, or multiple zero entries along the axis.
pub fn run_prod_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    dim: usize,
) -> FireResult<PooledCpuBuffer> {
    ensure_float_dtype(x.dtype, "prod_backward")?;
    if grad_out.dtype != x.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "prod_backward dtype mismatch: grad_out={}, x={}",
            grad_out.dtype, x.dtype
        )));
    }
    validate_view_strides(&x, "prod_backward")?;
    validate_view_strides(&grad_out, "prod_backward")?;
    validate_reduced_view_shape(grad_out.shape, x.shape, dim, "grad_out", "prod_backward")?;

    let g_buf = require_cpu_buf(&grad_out)?;
    let x_buf = require_cpu_buf(&x)?;

    let out_numel = x.shape.checked_numel()?;
    let out_bytes = checked_out_bytes(out_numel, x.dtype, "prod_backward")?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if out_numel == 0 {
        return Ok(out);
    }

    let (outer, axis_len, inner) = axis_layout(x.shape, dim)?;
    let axis_stride = x.strides.as_slice()[dim];

    let g_bytes = g_buf.as_slice();
    let x_bytes = x_buf.as_slice();
    let dst = out.as_mut_slice();

    let mut slice_vals = vec![0.0f64; axis_len];
    let mut prefix = vec![1.0f64; axis_len];
    let mut suffix = vec![1.0f64; axis_len];

    for o in 0..outer {
        for i in 0..inner {
            let out_idx = o * inner + i;
            let g_val = read_f64_at(
                g_bytes,
                grad_out.dtype,
                view_elem_offset(&grad_out, out_idx, "prod_backward")?,
            )?;
            let base = slice_base_offset(x.shape, x.strides, x.offset, dim, o, i, "prod_backward")?;

            for (k, slot) in slice_vals.iter_mut().enumerate() {
                let off = checked_axis_offset(base, k, axis_stride, "prod_backward")?;
                *slot = read_f64_at(x_bytes, x.dtype, off)?;
            }

            prefix[0] = 1.0;
            for k in 1..axis_len {
                prefix[k] = prefix[k - 1] * slice_vals[k - 1];
            }

            suffix[axis_len - 1] = 1.0;
            for k in (0..axis_len - 1).rev() {
                suffix[k] = suffix[k + 1] * slice_vals[k + 1];
            }

            for (k, (&p, &s)) in prefix.iter().zip(suffix.iter()).enumerate() {
                let gx = g_val * p * s;
                let dst_flat = (o * axis_len + k) * inner + i;
                write_f64_at(dst, x.dtype, dst_flat, gx)?;
            }
        }
    }
    Ok(out)
}

/// Counts nonzero elements across the entire tensor (`dim == None`) or along a specific axis
/// (`dim == Some(d)`), supporting all 17 `DType` variants and always outputting `DType::I64`.
///
/// Matches PyTorch semantics: `NaN` counts as nonzero, `+/-0.0` counts as zero, and complex
/// elements count as nonzero iff `re != 0.0 || im != 0.0`.
pub fn run_count_nonzero(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    dim: Option<usize>,
) -> FireResult<PooledCpuBuffer> {
    validate_view_strides(&x, "count_nonzero")?;
    let src_buf = require_cpu_buf(&x)?;
    let src = src_buf.as_slice();

    match dim {
        None => {
            let mut out = pool.alloc_zeroed(DType::I64.byte_size())?;
            let numel = x.shape.checked_numel()?;
            let mut count = 0i128;
            for flat in 0..numel {
                let idx = view_elem_offset(&x, flat, "count_nonzero")?;
                if is_nonzero_at(src, x.dtype, idx, "count_nonzero")? {
                    count += 1;
                }
            }
            write_i128_at(out.as_mut_slice(), DType::I64, 0, count, "count_nonzero")?;
            Ok(out)
        }
        Some(d) => {
            let out_shape = reduce_output_shape(x.shape, d, false)?;
            let out_numel = out_shape.checked_numel()?;
            let out_bytes = checked_out_bytes(out_numel, DType::I64, "count_nonzero")?;
            let mut out = pool.alloc_zeroed(out_bytes)?;
            if out_numel == 0 {
                return Ok(out);
            }
            let (outer, axis_len, inner) = axis_layout(x.shape, d)?;
            if axis_len == 0 {
                return Ok(out);
            }
            let axis_stride = x.strides.as_slice()[d];

            let dst = out.as_mut_slice();
            for o in 0..outer {
                for i in 0..inner {
                    let base =
                        slice_base_offset(x.shape, x.strides, x.offset, d, o, i, "count_nonzero")?;
                    let mut count = 0i128;
                    for k in 0..axis_len {
                        let off = checked_axis_offset(base, k, axis_stride, "count_nonzero")?;
                        if is_nonzero_at(src, x.dtype, off, "count_nonzero")? {
                            count += 1;
                        }
                    }
                    write_i128_at(dst, DType::I64, o * inner + i, count, "count_nonzero")?;
                }
            }
            Ok(out)
        }
    }
}
