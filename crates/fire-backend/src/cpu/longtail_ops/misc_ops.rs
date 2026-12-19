use std::sync::Arc;

use fire_alloc::{CpuSlabPool, PooledCpuBuffer};
use fire_types::{DType, FireError, FireResult, Shape};

use crate::cpu::{ensure_float_dtype, read_f64_at, require_cpu_buf, write_f64_at};
use crate::dispatch_surface::axis_layout;
use crate::TensorView;

use super::{
    checked_byte_len, read_any_as_complex_f64, read_complex_f64_at, read_int_or_bool_as_u64,
    read_scalar_as_f64, sign_f64, validate_view_strides, view_elem_offset, write_complex_f64_at,
    write_int_from_u64,
};

/// Exact PyTorch `RenormKernel.cpp` denominator epsilon (`1e-7`).
const RENORM_EPS: f64 = 1e-7;

// Kronecker Product (`kron`)

/// Validates input views and `out_dtype`, returning the left-padded Kronecker product output shape.
pub fn validate_kron(
    a: &TensorView<'_>,
    b: &TensorView<'_>,
    out_dtype: DType,
) -> FireResult<Shape> {
    let op = "kron";
    validate_view_strides(a, op)?;
    validate_view_strides(b, op)?;

    if !out_dtype.is_complex() && (a.dtype.is_complex() || b.dtype.is_complex()) {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: complex inputs ({}, {}) require a complex out_dtype, got {out_dtype}",
            a.dtype, b.dtype
        )));
    }
    if !(out_dtype.is_floating_point() || out_dtype.is_complex())
        && (a.dtype.is_floating_point() || b.dtype.is_floating_point())
    {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: floating-point inputs ({}, {}) require floating-point or complex out_dtype, got {out_dtype}",
            a.dtype, b.dtype
        )));
    }
    if out_dtype == DType::Bool && (a.dtype != DType::Bool || b.dtype != DType::Bool) {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: Bool out_dtype requires Bool inputs, got {} and {}",
            a.dtype, b.dtype
        )));
    }

    let a_dims = a.shape.dims();
    let b_dims = b.shape.dims();
    let max_rank = a_dims.len().max(b_dims.len());
    let pad_a = max_rank - a_dims.len();
    let pad_b = max_rank - b_dims.len();

    let mut out_dims = Vec::with_capacity(max_rank);
    for k in 0..max_rank {
        let da = if k < pad_a { 1 } else { a_dims[k - pad_a] };
        let db = if k < pad_b { 1 } else { b_dims[k - pad_b] };
        let dk = da.checked_mul(db).ok_or_else(|| {
            FireError::InvalidArgument(format!(
                "{op}: output dimension {k} overflows usize ({da} * {db})"
            ))
        })?;
        out_dims.push(dk);
    }
    Shape::try_new(&out_dims)
}

/// Computes the Kronecker product `kron(a, b)` on CPU across float, complex, integer, and `Bool` dtypes.
pub fn run_kron(
    pool: &Arc<CpuSlabPool>,
    a: TensorView<'_>,
    b: TensorView<'_>,
    out_dtype: DType,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    let op = "kron";
    let out_shape = validate_kron(&a, &b, out_dtype)?;
    let a_bytes = require_cpu_buf(&a)?.as_slice();
    let b_bytes = require_cpu_buf(&b)?.as_slice();

    let out_numel = out_shape.checked_numel()?;
    let out_bytes = checked_byte_len(out_numel, out_dtype, op)?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if out_numel == 0 {
        return Ok((out_shape, out));
    }
    let out_slice = out.as_mut_slice();

    let a_dims = a.shape.dims();
    let b_dims = b.shape.dims();
    let a_strides = a.strides.as_slice();
    let b_strides = b.strides.as_slice();
    let max_rank = a_dims.len().max(b_dims.len());
    let pad_a = max_rank - a_dims.len();
    let pad_b = max_rank - b_dims.len();

    let mut padded_a_strides = Vec::with_capacity(max_rank);
    let mut padded_b_dims = Vec::with_capacity(max_rank);
    let mut padded_b_strides = Vec::with_capacity(max_rank);
    let out_dims = out_shape.dims();
    for k in 0..max_rank {
        padded_a_strides.push(if k < pad_a { 0 } else { a_strides[k - pad_a] });
        padded_b_dims.push(if k < pad_b { 1 } else { b_dims[k - pad_b] });
        padded_b_strides.push(if k < pad_b { 0 } else { b_strides[k - pad_b] });
    }

    for flat in 0..out_numel {
        let mut rem = flat;
        let mut a_idx = a.offset;
        let mut b_idx = b.offset;
        for d in (0..max_rank).rev() {
            let od = out_dims[d];
            let coord = rem % od;
            rem /= od;
            let bd = padded_b_dims[d];
            let a_coord = coord / bd;
            let b_coord = coord % bd;
            a_idx = a_coord
                .checked_mul(padded_a_strides[d])
                .and_then(|v| a_idx.checked_add(v))
                .ok_or_else(|| FireError::OutOfBounds(format!("{op}: a index overflow")))?;
            b_idx = b_coord
                .checked_mul(padded_b_strides[d])
                .and_then(|v| b_idx.checked_add(v))
                .ok_or_else(|| FireError::OutOfBounds(format!("{op}: b index overflow")))?;
        }

        if out_dtype.is_complex() {
            let (ar, ai) = read_any_as_complex_f64(a_bytes, a.dtype, a_idx)?;
            let (br, bi) = read_any_as_complex_f64(b_bytes, b.dtype, b_idx)?;
            let re = ar * br - ai * bi;
            let im = ar * bi + ai * br;
            write_complex_f64_at(out_slice, out_dtype, flat, re, im)?;
        } else if out_dtype.is_floating_point() {
            let va = read_scalar_as_f64(a_bytes, a.dtype, a_idx)?;
            let vb = read_scalar_as_f64(b_bytes, b.dtype, b_idx)?;
            write_f64_at(out_slice, out_dtype, flat, va * vb)?;
        } else if out_dtype == DType::Bool {
            let va = read_int_or_bool_as_u64(a_bytes, a.dtype, a_idx)? != 0;
            let vb = read_int_or_bool_as_u64(b_bytes, b.dtype, b_idx)? != 0;
            out_slice[flat] = u8::from(va && vb);
        } else {
            let va = read_int_or_bool_as_u64(a_bytes, a.dtype, a_idx)?;
            let vb = read_int_or_bool_as_u64(b_bytes, b.dtype, b_idx)?;
            write_int_from_u64(out_slice, out_dtype, flat, va.wrapping_mul(vb))?;
        }
    }

    Ok((out_shape, out))
}

// `renorm` & `renorm_backward`

/// Validates arguments for `renorm` / `renorm_backward`.
pub fn validate_renorm(x: &TensorView<'_>, p: f64, dim: usize, maxnorm: f64) -> FireResult<()> {
    let op = "renorm";
    ensure_float_dtype(x.dtype, op)?;
    validate_view_strides(x, op)?;
    if x.shape.rank() == 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op}: requires tensor with rank >= 1, got shape {}",
            x.shape
        )));
    }
    if dim >= x.shape.rank() {
        return Err(FireError::InvalidArgument(format!(
            "{op}: dimension {dim} out of range for shape {}",
            x.shape
        )));
    }
    if p.is_nan() || p <= 0.0 || p == f64::NEG_INFINITY {
        return Err(FireError::InvalidArgument(format!(
            "{op}: p must be strictly positive finite or +inf, got {p}"
        )));
    }
    if !maxnorm.is_finite() || maxnorm < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "{op}: maxnorm must be non-negative and finite, got {maxnorm}"
        )));
    }
    Ok(())
}

/// Computes the slice `p`-norm along all dimensions except `dim` for slice index `slice_i` in `f64`
/// with overflow-safe scaling.
#[allow(clippy::too_many_arguments)]
fn compute_slice_pnorm(
    x: &TensorView<'_>,
    x_bytes: &[u8],
    outer: usize,
    axis_len: usize,
    inner: usize,
    slice_i: usize,
    p: f64,
    op: &str,
) -> FireResult<f64> {
    let mut max_abs = 0.0f64;
    let mut has_nan = false;
    for o in 0..outer {
        let base = (o * axis_len + slice_i) * inner;
        for k in 0..inner {
            let elem_idx = view_elem_offset(x, base + k, op)?;
            let v = read_f64_at(x_bytes, x.dtype, elem_idx)?;
            if v.is_nan() {
                has_nan = true;
            } else {
                let a = v.abs();
                if a > max_abs {
                    max_abs = a;
                }
            }
        }
    }
    if has_nan {
        return Ok(f64::NAN);
    }
    if p == f64::INFINITY || max_abs == 0.0 || max_abs.is_infinite() {
        return Ok(max_abs);
    }
    if p == 1.0 {
        let mut sum = 0.0f64;
        for o in 0..outer {
            let base = (o * axis_len + slice_i) * inner;
            for k in 0..inner {
                let elem_idx = view_elem_offset(x, base + k, op)?;
                sum += read_f64_at(x_bytes, x.dtype, elem_idx)?.abs();
            }
        }
        return Ok(sum);
    }
    if p == 2.0 {
        let mut sum_sq = 0.0f64;
        for o in 0..outer {
            let base = (o * axis_len + slice_i) * inner;
            for k in 0..inner {
                let elem_idx = view_elem_offset(x, base + k, op)?;
                let scaled = read_f64_at(x_bytes, x.dtype, elem_idx)?.abs() / max_abs;
                sum_sq += scaled * scaled;
            }
        }
        return Ok(max_abs * sum_sq.sqrt());
    }
    let mut sum_p = 0.0f64;
    for o in 0..outer {
        let base = (o * axis_len + slice_i) * inner;
        for k in 0..inner {
            let elem_idx = view_elem_offset(x, base + k, op)?;
            let scaled = read_f64_at(x_bytes, x.dtype, elem_idx)?.abs() / max_abs;
            sum_p += scaled.powf(p);
        }
    }
    Ok(max_abs * sum_p.powf(1.0 / p))
}

/// Applies PyTorch-exact `renorm(x, p, dim, maxnorm)` on CPU (`eps = 1e-7`).
pub fn run_renorm(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    p: f64,
    dim: usize,
    maxnorm: f64,
) -> FireResult<PooledCpuBuffer> {
    let op = "renorm";
    validate_renorm(&x, p, dim, maxnorm)?;
    let x_bytes = require_cpu_buf(&x)?.as_slice();
    let numel = x.shape.checked_numel()?;
    let out_bytes = checked_byte_len(numel, x.dtype, op)?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if numel == 0 {
        return Ok(out);
    }
    let out_slice = out.as_mut_slice();
    let (outer, axis_len, inner) = axis_layout(x.shape, dim)?;

    for i in 0..axis_len {
        let norm = compute_slice_pnorm(&x, x_bytes, outer, axis_len, inner, i, p, op)?;
        let scale = if norm > maxnorm {
            maxnorm / (norm + RENORM_EPS)
        } else {
            1.0
        };
        for o in 0..outer {
            let base = (o * axis_len + i) * inner;
            for k in 0..inner {
                let flat = base + k;
                let elem_idx = view_elem_offset(&x, flat, op)?;
                let v = read_f64_at(x_bytes, x.dtype, elem_idx)?;
                write_f64_at(out_slice, x.dtype, flat, v * scale)?;
            }
        }
    }
    Ok(out)
}

/// Computes the exact PyTorch-parity VJP for `renorm(x, p, dim, maxnorm)` on CPU.
pub fn run_renorm_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    p: f64,
    dim: usize,
    maxnorm: f64,
) -> FireResult<PooledCpuBuffer> {
    let op = "renorm_backward";
    validate_renorm(&x, p, dim, maxnorm)?;
    validate_view_strides(&grad_out, op)?;
    if grad_out.shape != x.shape {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: grad_out shape {} does not match x shape {}",
            grad_out.shape, x.shape
        )));
    }
    if grad_out.dtype != x.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: grad_out dtype {} does not match x dtype {}",
            grad_out.dtype, x.dtype
        )));
    }

    let g_bytes = require_cpu_buf(&grad_out)?.as_slice();
    let x_bytes = require_cpu_buf(&x)?.as_slice();
    let numel = x.shape.checked_numel()?;
    let out_bytes = checked_byte_len(numel, x.dtype, op)?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if numel == 0 {
        return Ok(out);
    }
    let out_slice = out.as_mut_slice();
    let (outer, axis_len, inner) = axis_layout(x.shape, dim)?;

    for i in 0..axis_len {
        let norm = compute_slice_pnorm(&x, x_bytes, outer, axis_len, inner, i, p, op)?;
        if norm.is_nan() || norm <= maxnorm {
            for o in 0..outer {
                let base = (o * axis_len + i) * inner;
                for k in 0..inner {
                    let flat = base + k;
                    let g_idx = view_elem_offset(&grad_out, flat, op)?;
                    let g_val = read_f64_at(g_bytes, grad_out.dtype, g_idx)?;
                    write_f64_at(out_slice, x.dtype, flat, g_val)?;
                }
            }
            continue;
        }

        let mut dot_gx = 0.0f64;
        let mut inf_ties = 0usize;
        for o in 0..outer {
            let base = (o * axis_len + i) * inner;
            for k in 0..inner {
                let flat = base + k;
                let g_idx = view_elem_offset(&grad_out, flat, op)?;
                let x_idx = view_elem_offset(&x, flat, op)?;
                let g_val = read_f64_at(g_bytes, grad_out.dtype, g_idx)?;
                let x_val = read_f64_at(x_bytes, x.dtype, x_idx)?;
                dot_gx += g_val * x_val;
                if p == f64::INFINITY && (x_val.abs() == norm || x_val.is_nan()) {
                    inf_ties += 1;
                }
            }
        }

        let invnorm = 1.0 / (norm + RENORM_EPS);
        let scale = maxnorm * invnorm;

        for o in 0..outer {
            let base = (o * axis_len + i) * inner;
            for k in 0..inner {
                let flat = base + k;
                let g_idx = view_elem_offset(&grad_out, flat, op)?;
                let x_idx = view_elem_offset(&x, flat, op)?;
                let g_val = read_f64_at(g_bytes, grad_out.dtype, g_idx)?;
                let x_val = read_f64_at(x_bytes, x.dtype, x_idx)?;

                let nb = if p == 1.0 {
                    sign_f64(x_val) * dot_gx
                } else if p == 2.0 {
                    if norm == 0.0 {
                        0.0
                    } else {
                        dot_gx * (x_val / norm)
                    }
                } else if p == f64::INFINITY {
                    if (x_val.abs() == norm || x_val.is_nan()) && inf_ties > 0 {
                        sign_f64(x_val) * (dot_gx / (inf_ties as f64))
                    } else {
                        0.0
                    }
                } else if x_val == 0.0 || norm == 0.0 {
                    0.0
                } else {
                    sign_f64(x_val) * (x_val.abs() / norm).powf(p - 1.0) * dot_gx
                };

                let dx_val = scale * (g_val - invnorm * nb);
                write_f64_at(out_slice, x.dtype, flat, dx_val)?;
            }
        }
    }

    Ok(out)
}

// `hardshrink` & `hardshrink_backward`

/// Validates arguments for `hardshrink` / `hardshrink_backward`.
pub fn validate_hardshrink(x: &TensorView<'_>, lambd: f64) -> FireResult<()> {
    let op = "hardshrink";
    ensure_float_dtype(x.dtype, op)?;
    validate_view_strides(x, op)?;
    if lambd.is_nan() || lambd < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "{op}: lambd must be >= 0.0 (and non-NaN), got {lambd}"
        )));
    }
    Ok(())
}

/// Applies `hardshrink(x, lambd)`: outputs `x` where `|x| > lambd` (or NaN), else `0.0`.
pub fn run_hardshrink(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    lambd: f64,
) -> FireResult<PooledCpuBuffer> {
    let op = "hardshrink";
    validate_hardshrink(&x, lambd)?;
    let x_bytes = require_cpu_buf(&x)?.as_slice();
    let numel = x.shape.checked_numel()?;
    let out_bytes = checked_byte_len(numel, x.dtype, op)?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if numel == 0 {
        return Ok(out);
    }
    let out_slice = out.as_mut_slice();
    for flat in 0..numel {
        let x_idx = view_elem_offset(&x, flat, op)?;
        let v = read_f64_at(x_bytes, x.dtype, x_idx)?;
        let res = if (-lambd..=lambd).contains(&v) {
            0.0
        } else {
            v
        };
        write_f64_at(out_slice, x.dtype, flat, res)?;
    }
    Ok(out)
}

/// Applies `hardshrink_backward(grad_out, x, lambd)`: outputs `grad_out` where `|x| > lambd`, else `0.0`.
pub fn run_hardshrink_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    lambd: f64,
) -> FireResult<PooledCpuBuffer> {
    let op = "hardshrink_backward";
    validate_hardshrink(&x, lambd)?;
    validate_view_strides(&grad_out, op)?;
    if grad_out.shape != x.shape {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: grad_out shape {} does not match x shape {}",
            grad_out.shape, x.shape
        )));
    }
    if grad_out.dtype != x.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: grad_out dtype {} does not match x dtype {}",
            grad_out.dtype, x.dtype
        )));
    }
    let g_bytes = require_cpu_buf(&grad_out)?.as_slice();
    let x_bytes = require_cpu_buf(&x)?.as_slice();
    let numel = x.shape.checked_numel()?;
    let out_bytes = checked_byte_len(numel, x.dtype, op)?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if numel == 0 {
        return Ok(out);
    }
    let out_slice = out.as_mut_slice();
    for flat in 0..numel {
        let g_idx = view_elem_offset(&grad_out, flat, op)?;
        let x_idx = view_elem_offset(&x, flat, op)?;
        let g = read_f64_at(g_bytes, grad_out.dtype, g_idx)?;
        let v = read_f64_at(x_bytes, x.dtype, x_idx)?;
        let res = if (-lambd..=lambd).contains(&v) {
            0.0
        } else {
            g
        };
        write_f64_at(out_slice, x.dtype, flat, res)?;
    }
    Ok(out)
}

// `unfold1d_view_backward`

/// Validates `unfold1d_view_backward` inputs and returns `(outer, in_dim_len, inner, num_windows)`.
pub fn validate_unfold1d_view_backward(
    grad_out: &TensorView<'_>,
    in_shape: &Shape,
    dim: usize,
    size: usize,
    step: usize,
) -> FireResult<(usize, usize, usize, usize)> {
    let op = "unfold1d_view_backward";
    if !(grad_out.dtype.is_floating_point() || grad_out.dtype.is_complex()) {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: requires floating-point or complex dtype, got {}",
            grad_out.dtype
        )));
    }
    validate_view_strides(grad_out, op)?;

    let in_dims = in_shape.dims();
    let in_rank = in_dims.len();
    if in_rank == 0 || dim >= in_rank {
        return Err(FireError::InvalidArgument(format!(
            "{op}: dimension {dim} out of range for input shape {in_shape}"
        )));
    }
    if step == 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op}: step must be > 0, got 0"
        )));
    }
    let in_dim_len = in_dims[dim];
    if size > in_dim_len {
        return Err(FireError::InvalidArgument(format!(
            "{op}: window size {size} exceeds dimension {dim} length {in_dim_len}"
        )));
    }
    let num_windows = (in_dim_len - size) / step + 1;

    let mut expected_grad_dims = Vec::with_capacity(in_rank + 1);
    for (d, &len) in in_dims.iter().enumerate() {
        expected_grad_dims.push(if d == dim { num_windows } else { len });
    }
    expected_grad_dims.push(size);
    if grad_out.shape.dims() != expected_grad_dims.as_slice() {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: grad_out shape {} does not match expected unfolded shape {:?}",
            grad_out.shape,
            expected_grad_dims.as_slice()
        )));
    }
    let (outer, axis_len, inner) = axis_layout(in_shape, dim)?;
    Ok((outer, axis_len, inner, num_windows))
}

/// Scatter-adds `grad_out[..., w, ..., k]` into `dx[..., w * step + k, ...]` on CPU
/// for `F32`, `F64`, `F16`, `BF16`, `Complex64`, and `Complex128` (plus FP8).
pub fn run_unfold1d_view_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    in_shape: &Shape,
    dim: usize,
    size: usize,
    step: usize,
) -> FireResult<PooledCpuBuffer> {
    let op = "unfold1d_view_backward";
    let (outer, in_dim_len, inner, num_windows) =
        validate_unfold1d_view_backward(&grad_out, in_shape, dim, size, step)?;
    let g_bytes = require_cpu_buf(&grad_out)?.as_slice();
    let in_numel = in_shape.checked_numel()?;
    let out_bytes = checked_byte_len(in_numel, grad_out.dtype, op)?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if in_numel == 0 || size == 0 || num_windows == 0 {
        return Ok(out);
    }
    let out_slice = out.as_mut_slice();

    if grad_out.dtype.is_complex() {
        let mut acc = vec![(0.0f64, 0.0f64); in_numel];
        for o in 0..outer {
            for w in 0..num_windows {
                let g_ow = (o * num_windows + w) * inner;
                let w_step = w * step;
                for i in 0..inner {
                    let g_base = (g_ow + i) * size;
                    for k in 0..size {
                        let g_idx = view_elem_offset(&grad_out, g_base + k, op)?;
                        let (re, im) = read_complex_f64_at(g_bytes, grad_out.dtype, g_idx)?;
                        let dst_flat = (o * in_dim_len + (w_step + k)) * inner + i;
                        acc[dst_flat].0 += re;
                        acc[dst_flat].1 += im;
                    }
                }
            }
        }
        for (idx, &(re, im)) in acc.iter().enumerate() {
            write_complex_f64_at(out_slice, grad_out.dtype, idx, re, im)?;
        }
    } else {
        let mut acc = vec![0.0f64; in_numel];
        for o in 0..outer {
            for w in 0..num_windows {
                let g_ow = (o * num_windows + w) * inner;
                let w_step = w * step;
                for i in 0..inner {
                    let g_base = (g_ow + i) * size;
                    for k in 0..size {
                        let g_idx = view_elem_offset(&grad_out, g_base + k, op)?;
                        let v = read_f64_at(g_bytes, grad_out.dtype, g_idx)?;
                        let dst_flat = (o * in_dim_len + (w_step + k)) * inner + i;
                        acc[dst_flat] += v;
                    }
                }
            }
        }
        for (idx, &val) in acc.iter().enumerate() {
            write_f64_at(out_slice, grad_out.dtype, idx, val)?;
        }
    }

    Ok(out)
}
