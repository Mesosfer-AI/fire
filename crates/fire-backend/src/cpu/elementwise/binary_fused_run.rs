//! CPU broadcast binary, fused pointwise, `atan2`, `fmod`, `remainder`, and `lerp` kernels.

use std::sync::Arc;

use fire_alloc::{CpuSlabPool, PooledCpuBuffer};
use fire_types::{DType, FireError, FireResult, Shape, Strides};

use crate::cpu::{
    ensure_float_dtype, is_aligned_4, read_f64_at, read_float_at, require_cpu_buf, write_f64_at,
    write_float_at,
};
use crate::{BinaryOp, FusedStep, TensorView};

use super::scalar_math::{
    apply_binary_f32, apply_binary_f64, apply_unary_f32, apply_unary_f64, lerp_f32, lerp_f64,
    read_i16_at, read_int_or_bool_at, read_u64_at, remainder_f32, remainder_f64,
    write_cast_from_i64, write_cast_from_u64, write_i16_at,
};

/// Executes a broadcast/strided binary kernel on CPU.
pub(crate) fn run_binary(
    pool: &Arc<CpuSlabPool>,
    op: BinaryOp,
    a: TensorView<'_>,
    b: TensorView<'_>,
    out_shape: &Shape,
) -> FireResult<PooledCpuBuffer> {
    if a.dtype != b.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "Binary op dtype mismatch: {} vs {}",
            a.dtype, b.dtype
        )));
    }
    if a.dtype == DType::I16 {
        return run_binary_i16(pool, op, a, b, out_shape);
    }
    ensure_float_dtype(a.dtype, "binary")?;
    let a_buf = require_cpu_buf(&a)?;
    let b_buf = require_cpu_buf(&b)?;
    let a_strides = a.strides.expand(a.shape, out_shape)?;
    let b_strides = b.strides.expand(b.shape, out_shape)?;

    let numel = out_shape.numel();
    let mut out = pool.alloc_zeroed(numel * a.dtype.byte_size())?;
    if numel == 0 {
        return Ok(out);
    }

    if a.dtype == DType::F32 && is_aligned_4(a_buf) && is_aligned_4(b_buf) {
        let a_s = a_buf.as_f32_slice();
        let b_s = b_buf.as_f32_slice();
        let dst = out.as_f32_mut_slice();
        let dense_same_shape =
            a.shape == out_shape && b.shape == out_shape && a.is_contiguous() && b.is_contiguous();

        if dense_same_shape {
            let a_end = a.offset + numel;
            let b_end = b.offset + numel;
            if a_end > a_s.len() || b_end > b_s.len() {
                return Err(FireError::OutOfBounds(
                    "Binary contiguous view exceeds storage length".into(),
                ));
            }
            for ((o, &av), &bv) in dst
                .iter_mut()
                .zip(&a_s[a.offset..a_end])
                .zip(&b_s[b.offset..b_end])
            {
                *o = apply_binary_f32(op, av, bv);
            }
        } else {
            for (flat, o) in dst.iter_mut().enumerate() {
                let ia = a_strides.offset_for_flat(out_shape, a.offset, flat);
                let ib = b_strides.offset_for_flat(out_shape, b.offset, flat);
                let av = *a_s.get(ia).ok_or_else(|| {
                    FireError::OutOfBounds(format!("Binary LHS index {ia} out of bounds"))
                })?;
                let bv = *b_s.get(ib).ok_or_else(|| {
                    FireError::OutOfBounds(format!("Binary RHS index {ib} out of bounds"))
                })?;
                *o = apply_binary_f32(op, av, bv);
            }
        }
        return Ok(out);
    }

    if a.dtype == DType::F64 {
        let a_bytes = a_buf.as_slice();
        let b_bytes = b_buf.as_slice();
        let dst_bytes = out.as_mut_slice();
        for flat in 0..numel {
            let ia = a_strides.offset_for_flat(out_shape, a.offset, flat);
            let ib = b_strides.offset_for_flat(out_shape, b.offset, flat);
            let av = read_f64_at(a_bytes, DType::F64, ia)?;
            let bv = read_f64_at(b_bytes, DType::F64, ib)?;
            write_f64_at(dst_bytes, DType::F64, flat, apply_binary_f64(op, av, bv))?;
        }
        return Ok(out);
    }

    let a_bytes = a_buf.as_slice();
    let b_bytes = b_buf.as_slice();
    let dst_bytes = out.as_mut_slice();
    for flat in 0..numel {
        let ia = a_strides.offset_for_flat(out_shape, a.offset, flat);
        let ib = b_strides.offset_for_flat(out_shape, b.offset, flat);
        let av = read_float_at(a_bytes, a.dtype, ia)?;
        let bv = read_float_at(b_bytes, b.dtype, ib)?;
        write_float_at(dst_bytes, a.dtype, flat, apply_binary_f32(op, av, bv))?;
    }
    Ok(out)
}

/// Executes broadcast/strided `DType::I16` integer binary kernels (`Add`/`Sub`/`Mul` wrapping,
/// truncating `Div` rejecting division by zero, `Maximum`, `Minimum`).
fn run_binary_i16(
    pool: &Arc<CpuSlabPool>,
    op: BinaryOp,
    a: TensorView<'_>,
    b: TensorView<'_>,
    out_shape: &Shape,
) -> FireResult<PooledCpuBuffer> {
    let a_buf = require_cpu_buf(&a)?;
    let b_buf = require_cpu_buf(&b)?;
    let a_strides = a.strides.expand(a.shape, out_shape)?;
    let b_strides = b.strides.expand(b.shape, out_shape)?;
    let numel = out_shape.numel();
    let out_bytes = numel
        .checked_mul(DType::I16.byte_size())
        .ok_or_else(|| FireError::OutOfBounds("binary I16 output byte size overflow".into()))?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if numel == 0 {
        return Ok(out);
    }

    let a_bytes = a_buf.as_slice();
    let b_bytes = b_buf.as_slice();
    let dst_bytes = out.as_mut_slice();
    for flat in 0..numel {
        let ia = a_strides.offset_for_flat(out_shape, a.offset, flat);
        let ib = b_strides.offset_for_flat(out_shape, b.offset, flat);
        let av = read_i16_at(a_bytes, ia, "binary")?;
        let bv = read_i16_at(b_bytes, ib, "binary")?;
        let res = match op {
            BinaryOp::Add => av.wrapping_add(bv),
            BinaryOp::Sub => av.wrapping_sub(bv),
            BinaryOp::Mul => av.wrapping_mul(bv),
            BinaryOp::Div => {
                if bv == 0 {
                    return Err(FireError::InvalidArgument(
                        "binary Div: integer division by zero".into(),
                    ));
                }
                av.wrapping_div(bv)
            }
            BinaryOp::Maximum => av.max(bv),
            BinaryOp::Minimum => av.min(bv),
        };
        write_i16_at(dst_bytes, flat, res, "binary")?;
    }
    Ok(out)
}

/// Validates a fused pointwise program against `num_inputs`.
pub(crate) fn validate_fused_steps(steps: &[FusedStep], num_inputs: usize) -> FireResult<()> {
    if steps.is_empty() {
        return Err(FireError::InvalidArgument(
            "Fused pointwise chain cannot be empty".into(),
        ));
    }
    for &step in steps {
        match step {
            FusedStep::LoadInput(idx) | FusedStep::BinaryWithInput(_, idx) => {
                if idx >= num_inputs {
                    return Err(FireError::OutOfBounds(format!(
                        "FusedStep references input {idx}, but only {num_inputs} inputs provided"
                    )));
                }
            }
            FusedStep::AddConst(_) | FusedStep::MulConst(_) | FusedStep::Unary(_) => {}
        }
    }
    Ok(())
}

/// Executes an arbitrary `&[FusedStep]` chain in a single fused CPU pass with zero intermediates.
pub(crate) fn run_fused_pointwise(
    pool: &Arc<CpuSlabPool>,
    steps: &[FusedStep],
    inputs: &[TensorView<'_>],
    out_shape: &Shape,
) -> FireResult<PooledCpuBuffer> {
    validate_fused_steps(steps, inputs.len())?;

    let dtype = inputs.first().map_or(DType::F32, |v| v.dtype);
    ensure_float_dtype(dtype, "fused_pointwise")?;

    let mut bufs: Vec<&PooledCpuBuffer> = Vec::with_capacity(inputs.len());
    let mut expanded_strides: Vec<Strides> = Vec::with_capacity(inputs.len());
    let mut all_dense_f32 = dtype == DType::F32;

    for inp in inputs {
        if inp.dtype != dtype {
            return Err(FireError::DTypeMismatch(format!(
                "Fused pointwise input dtype mismatch: expected {dtype}, got {}",
                inp.dtype
            )));
        }
        let buf = require_cpu_buf(inp)?;
        if inp.shape != out_shape || !inp.is_dense_zero_offset() || !is_aligned_4(buf) {
            all_dense_f32 = false;
        }
        bufs.push(buf);
        expanded_strides.push(inp.strides.expand(inp.shape, out_shape)?);
    }

    let numel = out_shape.numel();
    let mut out = pool.alloc_zeroed(numel * dtype.byte_size())?;
    if numel == 0 {
        return Ok(out);
    }

    if all_dense_f32 {
        let slices: Vec<&[f32]> = bufs.iter().map(|b| b.as_f32_slice()).collect();
        for (i, s) in slices.iter().enumerate() {
            if s.len() < numel {
                return Err(FireError::OutOfBounds(format!(
                    "Fused input {i} length {} < output numel {numel}",
                    s.len()
                )));
            }
        }
        let dst = out.as_f32_mut_slice();
        for (flat, o) in dst.iter_mut().enumerate() {
            let mut acc = 0.0f32;
            for &step in steps {
                acc = match step {
                    FusedStep::LoadInput(idx) => slices[idx][flat],
                    FusedStep::AddConst(c) => acc + c,
                    FusedStep::MulConst(c) => acc * c,
                    FusedStep::Unary(op) => apply_unary_f32(op, acc),
                    FusedStep::BinaryWithInput(op, idx) => {
                        apply_binary_f32(op, acc, slices[idx][flat])
                    }
                };
            }
            *o = acc;
        }
        return Ok(out);
    }

    if dtype == DType::F64 {
        let dst_bytes = out.as_mut_slice();
        for flat in 0..numel {
            let mut acc = 0.0f64;
            for &step in steps {
                acc = match step {
                    FusedStep::LoadInput(idx) => {
                        let pos = expanded_strides[idx].offset_for_flat(
                            out_shape,
                            inputs[idx].offset,
                            flat,
                        );
                        read_f64_at(bufs[idx].as_slice(), DType::F64, pos)?
                    }
                    FusedStep::AddConst(c) => acc + f64::from(c),
                    FusedStep::MulConst(c) => acc * f64::from(c),
                    FusedStep::Unary(op) => apply_unary_f64(op, acc),
                    FusedStep::BinaryWithInput(op, idx) => {
                        let pos = expanded_strides[idx].offset_for_flat(
                            out_shape,
                            inputs[idx].offset,
                            flat,
                        );
                        let rhs = read_f64_at(bufs[idx].as_slice(), DType::F64, pos)?;
                        apply_binary_f64(op, acc, rhs)
                    }
                };
            }
            write_f64_at(dst_bytes, DType::F64, flat, acc)?;
        }
        return Ok(out);
    }

    let dst_bytes = out.as_mut_slice();
    for flat in 0..numel {
        let mut acc = 0.0f32;
        for &step in steps {
            acc = match step {
                FusedStep::LoadInput(idx) => {
                    let pos =
                        expanded_strides[idx].offset_for_flat(out_shape, inputs[idx].offset, flat);
                    read_float_at(bufs[idx].as_slice(), dtype, pos)?
                }
                FusedStep::AddConst(c) => acc + c,
                FusedStep::MulConst(c) => acc * c,
                FusedStep::Unary(op) => apply_unary_f32(op, acc),
                FusedStep::BinaryWithInput(op, idx) => {
                    let pos =
                        expanded_strides[idx].offset_for_flat(out_shape, inputs[idx].offset, flat);
                    let rhs = read_float_at(bufs[idx].as_slice(), dtype, pos)?;
                    apply_binary_f32(op, acc, rhs)
                }
            };
        }
        write_float_at(dst_bytes, dtype, flat, acc)?;
    }
    Ok(out)
}

/// Computes elementwise `atan2(y, x)` with PyTorch broadcasting on CPU.
pub fn run_atan2(
    pool: &Arc<CpuSlabPool>,
    y: TensorView<'_>,
    x: TensorView<'_>,
) -> FireResult<PooledCpuBuffer> {
    if y.dtype != x.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "atan2 dtype mismatch: {} vs {}",
            y.dtype, x.dtype
        )));
    }
    ensure_float_dtype(y.dtype, "atan2")?;
    let y_buf = require_cpu_buf(&y)?;
    let x_buf = require_cpu_buf(&x)?;
    let out_shape = Shape::broadcast(y.shape, x.shape)?;
    let y_strides = y.strides.expand(y.shape, &out_shape)?;
    let x_strides = x.strides.expand(x.shape, &out_shape)?;

    let numel = out_shape.numel();
    let out_bytes = numel
        .checked_mul(y.dtype.byte_size())
        .ok_or_else(|| FireError::OutOfBounds("atan2 output byte size overflow".into()))?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if numel == 0 {
        return Ok(out);
    }

    if y.dtype == DType::F32 && is_aligned_4(y_buf) && is_aligned_4(x_buf) {
        let y_s = y_buf.as_f32_slice();
        let x_s = x_buf.as_f32_slice();
        let dst = out.as_f32_mut_slice();
        for (flat, o) in dst.iter_mut().enumerate() {
            let iy = y_strides.offset_for_flat(&out_shape, y.offset, flat);
            let ix = x_strides.offset_for_flat(&out_shape, x.offset, flat);
            let yv = *y_s.get(iy).ok_or_else(|| {
                FireError::OutOfBounds(format!("atan2 y index {iy} out of bounds"))
            })?;
            let xv = *x_s.get(ix).ok_or_else(|| {
                FireError::OutOfBounds(format!("atan2 x index {ix} out of bounds"))
            })?;
            *o = f64::from(yv).atan2(f64::from(xv)) as f32;
        }
        return Ok(out);
    }

    let y_bytes = y_buf.as_slice();
    let x_bytes = x_buf.as_slice();
    let dst_bytes = out.as_mut_slice();
    for flat in 0..numel {
        let iy = y_strides.offset_for_flat(&out_shape, y.offset, flat);
        let ix = x_strides.offset_for_flat(&out_shape, x.offset, flat);
        let yv = read_f64_at(y_bytes, y.dtype, iy)?;
        let xv = read_f64_at(x_bytes, x.dtype, ix)?;
        write_f64_at(dst_bytes, y.dtype, flat, yv.atan2(xv))?;
    }
    Ok(out)
}

/// Computes `atan2(y, x)` backward (`dy = g * x / (x^2 + y^2)`, `dx = -g * y / (x^2 + y^2)`),
/// reducing gradients back to `y.shape` and `x.shape` when inputs were broadcast.
pub fn run_atan2_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    y: TensorView<'_>,
    x: TensorView<'_>,
) -> FireResult<(PooledCpuBuffer, PooledCpuBuffer)> {
    if y.dtype != x.dtype || grad_out.dtype != y.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "atan2_backward dtype mismatch: grad_out={}, y={}, x={}",
            grad_out.dtype, y.dtype, x.dtype
        )));
    }
    ensure_float_dtype(y.dtype, "atan2_backward")?;
    let out_shape = Shape::broadcast(y.shape, x.shape)?;
    if grad_out.shape != &out_shape {
        return Err(FireError::ShapeMismatch(format!(
            "atan2_backward grad_out shape {} does not match broadcast shape {out_shape}",
            grad_out.shape
        )));
    }

    let go_buf = require_cpu_buf(&grad_out)?;
    let y_buf = require_cpu_buf(&y)?;
    let x_buf = require_cpu_buf(&x)?;

    let y_numel = y.shape.numel();
    let x_numel = x.shape.numel();
    let elem_size = y.dtype.byte_size();
    let y_out_bytes = y_numel
        .checked_mul(elem_size)
        .ok_or_else(|| FireError::OutOfBounds("atan2_backward grad_y byte size overflow".into()))?;
    let x_out_bytes = x_numel
        .checked_mul(elem_size)
        .ok_or_else(|| FireError::OutOfBounds("atan2_backward grad_x byte size overflow".into()))?;
    let mut grad_y = pool.alloc_zeroed(y_out_bytes)?;
    let mut grad_x = pool.alloc_zeroed(x_out_bytes)?;

    let out_numel = out_shape.numel();
    if out_numel == 0 {
        return Ok((grad_y, grad_x));
    }

    let y_read_strides = y.strides.expand(y.shape, &out_shape)?;
    let x_read_strides = x.strides.expand(x.shape, &out_shape)?;
    let y_dst_strides = Strides::contiguous(y.shape).expand(y.shape, &out_shape)?;
    let x_dst_strides = Strides::contiguous(x.shape).expand(x.shape, &out_shape)?;

    let go_bytes = go_buf.as_slice();
    let y_bytes = y_buf.as_slice();
    let x_bytes = x_buf.as_slice();

    let mut acc_y = vec![0.0f64; y_numel];
    let mut acc_x = vec![0.0f64; x_numel];

    for flat in 0..out_numel {
        let ig = if grad_out.is_contiguous() {
            grad_out.offset + flat
        } else {
            grad_out
                .strides
                .offset_for_flat(grad_out.shape, grad_out.offset, flat)
        };
        let iy = y_read_strides.offset_for_flat(&out_shape, y.offset, flat);
        let ix = x_read_strides.offset_for_flat(&out_shape, x.offset, flat);
        let gv = read_f64_at(go_bytes, grad_out.dtype, ig)?;
        let yv = read_f64_at(y_bytes, y.dtype, iy)?;
        let xv = read_f64_at(x_bytes, x.dtype, ix)?;
        let denom = xv * xv + yv * yv;
        let dy = gv * (xv / denom);
        let dx = gv * (-yv / denom);

        let dy_idx = y_dst_strides.offset_for_flat(&out_shape, 0, flat);
        let dx_idx = x_dst_strides.offset_for_flat(&out_shape, 0, flat);
        acc_y[dy_idx] += dy;
        acc_x[dx_idx] += dx;
    }

    let gy_bytes = grad_y.as_mut_slice();
    for (idx, &v) in acc_y.iter().enumerate() {
        write_f64_at(gy_bytes, y.dtype, idx, v)?;
    }
    let gx_bytes = grad_x.as_mut_slice();
    for (idx, &v) in acc_x.iter().enumerate() {
        write_f64_at(gx_bytes, x.dtype, idx, v)?;
    }
    Ok((grad_y, grad_x))
}

/// Computes elementwise truncated remainder `fmod(a, b)` matching PyTorch `torch.fmod` with broadcasting.
pub fn run_fmod(
    pool: &Arc<CpuSlabPool>,
    a: TensorView<'_>,
    b: TensorView<'_>,
) -> FireResult<PooledCpuBuffer> {
    if a.dtype != b.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "fmod dtype mismatch: {} vs {}",
            a.dtype, b.dtype
        )));
    }
    if a.dtype == DType::Bool || a.dtype.is_complex() {
        return Err(FireError::DTypeMismatch(format!(
            "fmod does not support {} dtype",
            a.dtype
        )));
    }
    let a_buf = require_cpu_buf(&a)?;
    let b_buf = require_cpu_buf(&b)?;
    let out_shape = Shape::broadcast(a.shape, b.shape)?;
    let a_strides = a.strides.expand(a.shape, &out_shape)?;
    let b_strides = b.strides.expand(b.shape, &out_shape)?;

    let numel = out_shape.numel();
    let out_bytes = numel
        .checked_mul(a.dtype.byte_size())
        .ok_or_else(|| FireError::OutOfBounds("fmod output byte size overflow".into()))?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if numel == 0 {
        return Ok(out);
    }

    if a.dtype == DType::F32 && is_aligned_4(a_buf) && is_aligned_4(b_buf) {
        let a_s = a_buf.as_f32_slice();
        let b_s = b_buf.as_f32_slice();
        let dst = out.as_f32_mut_slice();
        for (flat, o) in dst.iter_mut().enumerate() {
            let ia = a_strides.offset_for_flat(&out_shape, a.offset, flat);
            let ib = b_strides.offset_for_flat(&out_shape, b.offset, flat);
            let av = *a_s.get(ia).ok_or_else(|| {
                FireError::OutOfBounds(format!("fmod a index {ia} out of bounds"))
            })?;
            let bv = *b_s.get(ib).ok_or_else(|| {
                FireError::OutOfBounds(format!("fmod b index {ib} out of bounds"))
            })?;
            *o = av % bv;
        }
        return Ok(out);
    }

    let a_bytes = a_buf.as_slice();
    let b_bytes = b_buf.as_slice();
    let dst_bytes = out.as_mut_slice();

    if a.dtype == DType::F64 {
        for flat in 0..numel {
            let ia = a_strides.offset_for_flat(&out_shape, a.offset, flat);
            let ib = b_strides.offset_for_flat(&out_shape, b.offset, flat);
            let av = read_f64_at(a_bytes, DType::F64, ia)?;
            let bv = read_f64_at(b_bytes, DType::F64, ib)?;
            write_f64_at(dst_bytes, DType::F64, flat, av % bv)?;
        }
    } else if a.dtype.is_floating_point() {
        for flat in 0..numel {
            let ia = a_strides.offset_for_flat(&out_shape, a.offset, flat);
            let ib = b_strides.offset_for_flat(&out_shape, b.offset, flat);
            let av = read_float_at(a_bytes, a.dtype, ia)?;
            let bv = read_float_at(b_bytes, b.dtype, ib)?;
            write_float_at(dst_bytes, a.dtype, flat, av % bv)?;
        }
    } else if a.dtype == DType::U64 {
        for flat in 0..numel {
            let ia = a_strides.offset_for_flat(&out_shape, a.offset, flat);
            let ib = b_strides.offset_for_flat(&out_shape, b.offset, flat);
            let av = read_u64_at(a_bytes, ia, "fmod")?;
            let bv = read_u64_at(b_bytes, ib, "fmod")?;
            if bv == 0 {
                return Err(FireError::InvalidArgument(
                    "fmod: integer division or modulo by zero".into(),
                ));
            }
            write_cast_from_u64(dst_bytes, DType::U64, flat, av % bv)?;
        }
    } else {
        for flat in 0..numel {
            let ia = a_strides.offset_for_flat(&out_shape, a.offset, flat);
            let ib = b_strides.offset_for_flat(&out_shape, b.offset, flat);
            let av = read_int_or_bool_at(a_bytes, a.dtype, ia)?;
            let bv = read_int_or_bool_at(b_bytes, b.dtype, ib)?;
            if bv == 0 {
                return Err(FireError::InvalidArgument(
                    "fmod: integer division or modulo by zero".into(),
                ));
            }
            let r = if av == i64::MIN && bv == -1 {
                0
            } else {
                av % bv
            };
            write_cast_from_i64(dst_bytes, a.dtype, flat, r)?;
        }
    }
    Ok(out)
}

/// Computes elementwise floored remainder `remainder(a, b)` matching PyTorch `torch.remainder` with broadcasting.
pub fn run_remainder(
    pool: &Arc<CpuSlabPool>,
    a: TensorView<'_>,
    b: TensorView<'_>,
) -> FireResult<PooledCpuBuffer> {
    if a.dtype != b.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "remainder dtype mismatch: {} vs {}",
            a.dtype, b.dtype
        )));
    }
    if a.dtype == DType::Bool || a.dtype.is_complex() {
        return Err(FireError::DTypeMismatch(format!(
            "remainder does not support {} dtype",
            a.dtype
        )));
    }
    let a_buf = require_cpu_buf(&a)?;
    let b_buf = require_cpu_buf(&b)?;
    let out_shape = Shape::broadcast(a.shape, b.shape)?;
    let a_strides = a.strides.expand(a.shape, &out_shape)?;
    let b_strides = b.strides.expand(b.shape, &out_shape)?;

    let numel = out_shape.numel();
    let out_bytes = numel
        .checked_mul(a.dtype.byte_size())
        .ok_or_else(|| FireError::OutOfBounds("remainder output byte size overflow".into()))?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if numel == 0 {
        return Ok(out);
    }

    if a.dtype == DType::F32 && is_aligned_4(a_buf) && is_aligned_4(b_buf) {
        let a_s = a_buf.as_f32_slice();
        let b_s = b_buf.as_f32_slice();
        let dst = out.as_f32_mut_slice();
        for (flat, o) in dst.iter_mut().enumerate() {
            let ia = a_strides.offset_for_flat(&out_shape, a.offset, flat);
            let ib = b_strides.offset_for_flat(&out_shape, b.offset, flat);
            let av = *a_s.get(ia).ok_or_else(|| {
                FireError::OutOfBounds(format!("remainder a index {ia} out of bounds"))
            })?;
            let bv = *b_s.get(ib).ok_or_else(|| {
                FireError::OutOfBounds(format!("remainder b index {ib} out of bounds"))
            })?;
            *o = remainder_f32(av, bv);
        }
        return Ok(out);
    }

    let a_bytes = a_buf.as_slice();
    let b_bytes = b_buf.as_slice();
    let dst_bytes = out.as_mut_slice();

    if a.dtype == DType::F64 {
        for flat in 0..numel {
            let ia = a_strides.offset_for_flat(&out_shape, a.offset, flat);
            let ib = b_strides.offset_for_flat(&out_shape, b.offset, flat);
            let av = read_f64_at(a_bytes, DType::F64, ia)?;
            let bv = read_f64_at(b_bytes, DType::F64, ib)?;
            write_f64_at(dst_bytes, DType::F64, flat, remainder_f64(av, bv))?;
        }
    } else if a.dtype.is_floating_point() {
        for flat in 0..numel {
            let ia = a_strides.offset_for_flat(&out_shape, a.offset, flat);
            let ib = b_strides.offset_for_flat(&out_shape, b.offset, flat);
            let av = read_float_at(a_bytes, a.dtype, ia)?;
            let bv = read_float_at(b_bytes, b.dtype, ib)?;
            write_float_at(dst_bytes, a.dtype, flat, remainder_f32(av, bv))?;
        }
    } else if a.dtype == DType::U64 {
        for flat in 0..numel {
            let ia = a_strides.offset_for_flat(&out_shape, a.offset, flat);
            let ib = b_strides.offset_for_flat(&out_shape, b.offset, flat);
            let av = read_u64_at(a_bytes, ia, "remainder")?;
            let bv = read_u64_at(b_bytes, ib, "remainder")?;
            if bv == 0 {
                return Err(FireError::InvalidArgument(
                    "remainder: integer division or modulo by zero".into(),
                ));
            }
            write_cast_from_u64(dst_bytes, DType::U64, flat, av % bv)?;
        }
    } else {
        for flat in 0..numel {
            let ia = a_strides.offset_for_flat(&out_shape, a.offset, flat);
            let ib = b_strides.offset_for_flat(&out_shape, b.offset, flat);
            let av = read_int_or_bool_at(a_bytes, a.dtype, ia)?;
            let bv = read_int_or_bool_at(b_bytes, b.dtype, ib)?;
            if bv == 0 {
                return Err(FireError::InvalidArgument(
                    "remainder: integer division or modulo by zero".into(),
                ));
            }
            let mut r = if av == i64::MIN && bv == -1 {
                0
            } else {
                av % bv
            };
            if r != 0 && ((r < 0) != (bv < 0)) {
                r = r.wrapping_add(bv);
            }
            write_cast_from_i64(dst_bytes, a.dtype, flat, r)?;
        }
    }
    Ok(out)
}

/// Computes elementwise linear interpolation `lerp(start, end, weight)` for a scalar `weight`
/// with PyTorch broadcasting and endpoint-exact branch selection.
pub fn run_lerp_scalar(
    pool: &Arc<CpuSlabPool>,
    start: TensorView<'_>,
    end: TensorView<'_>,
    weight: f64,
) -> FireResult<PooledCpuBuffer> {
    if start.dtype != end.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "lerp dtype mismatch: {} vs {}",
            start.dtype, end.dtype
        )));
    }
    ensure_float_dtype(start.dtype, "lerp")?;
    let s_buf = require_cpu_buf(&start)?;
    let e_buf = require_cpu_buf(&end)?;
    let out_shape = Shape::broadcast(start.shape, end.shape)?;
    let s_strides = start.strides.expand(start.shape, &out_shape)?;
    let e_strides = end.strides.expand(end.shape, &out_shape)?;

    let numel = out_shape.numel();
    let out_bytes = numel
        .checked_mul(start.dtype.byte_size())
        .ok_or_else(|| FireError::OutOfBounds("lerp output byte size overflow".into()))?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if numel == 0 {
        return Ok(out);
    }

    if start.dtype == DType::F32 && is_aligned_4(s_buf) && is_aligned_4(e_buf) {
        let w = weight as f32;
        let s_s = s_buf.as_f32_slice();
        let e_s = e_buf.as_f32_slice();
        let dst = out.as_f32_mut_slice();
        for (flat, o) in dst.iter_mut().enumerate() {
            let is = s_strides.offset_for_flat(&out_shape, start.offset, flat);
            let ie = e_strides.offset_for_flat(&out_shape, end.offset, flat);
            let sv = *s_s.get(is).ok_or_else(|| {
                FireError::OutOfBounds(format!("lerp start index {is} out of bounds"))
            })?;
            let ev = *e_s.get(ie).ok_or_else(|| {
                FireError::OutOfBounds(format!("lerp end index {ie} out of bounds"))
            })?;
            *o = lerp_f32(sv, ev, w);
        }
        return Ok(out);
    }

    let s_bytes = s_buf.as_slice();
    let e_bytes = e_buf.as_slice();
    let dst_bytes = out.as_mut_slice();

    if start.dtype == DType::F64 {
        for flat in 0..numel {
            let is = s_strides.offset_for_flat(&out_shape, start.offset, flat);
            let ie = e_strides.offset_for_flat(&out_shape, end.offset, flat);
            let sv = read_f64_at(s_bytes, DType::F64, is)?;
            let ev = read_f64_at(e_bytes, DType::F64, ie)?;
            write_f64_at(dst_bytes, DType::F64, flat, lerp_f64(sv, ev, weight))?;
        }
    } else {
        let w = weight as f32;
        for flat in 0..numel {
            let is = s_strides.offset_for_flat(&out_shape, start.offset, flat);
            let ie = e_strides.offset_for_flat(&out_shape, end.offset, flat);
            let sv = read_float_at(s_bytes, start.dtype, is)?;
            let ev = read_float_at(e_bytes, end.dtype, ie)?;
            write_float_at(dst_bytes, start.dtype, flat, lerp_f32(sv, ev, w))?;
        }
    }
    Ok(out)
}

/// Computes elementwise linear interpolation `lerp(start, end, weight)` with 3-way broadcasting.
pub fn run_lerp_tensor(
    pool: &Arc<CpuSlabPool>,
    start: TensorView<'_>,
    end: TensorView<'_>,
    weight: TensorView<'_>,
) -> FireResult<PooledCpuBuffer> {
    if start.dtype != end.dtype || start.dtype != weight.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "lerp dtype mismatch: start={}, end={}, weight={}",
            start.dtype, end.dtype, weight.dtype
        )));
    }
    ensure_float_dtype(start.dtype, "lerp")?;
    let s_buf = require_cpu_buf(&start)?;
    let e_buf = require_cpu_buf(&end)?;
    let w_buf = require_cpu_buf(&weight)?;
    let se_shape = Shape::broadcast(start.shape, end.shape)?;
    let out_shape = Shape::broadcast(&se_shape, weight.shape)?;
    let s_strides = start.strides.expand(start.shape, &out_shape)?;
    let e_strides = end.strides.expand(end.shape, &out_shape)?;
    let w_strides = weight.strides.expand(weight.shape, &out_shape)?;

    let numel = out_shape.numel();
    let out_bytes = numel
        .checked_mul(start.dtype.byte_size())
        .ok_or_else(|| FireError::OutOfBounds("lerp output byte size overflow".into()))?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if numel == 0 {
        return Ok(out);
    }

    if start.dtype == DType::F32
        && is_aligned_4(s_buf)
        && is_aligned_4(e_buf)
        && is_aligned_4(w_buf)
    {
        let s_s = s_buf.as_f32_slice();
        let e_s = e_buf.as_f32_slice();
        let w_s = w_buf.as_f32_slice();
        let dst = out.as_f32_mut_slice();
        for (flat, o) in dst.iter_mut().enumerate() {
            let is = s_strides.offset_for_flat(&out_shape, start.offset, flat);
            let ie = e_strides.offset_for_flat(&out_shape, end.offset, flat);
            let iw = w_strides.offset_for_flat(&out_shape, weight.offset, flat);
            let sv = *s_s.get(is).ok_or_else(|| {
                FireError::OutOfBounds(format!("lerp start index {is} out of bounds"))
            })?;
            let ev = *e_s.get(ie).ok_or_else(|| {
                FireError::OutOfBounds(format!("lerp end index {ie} out of bounds"))
            })?;
            let wv = *w_s.get(iw).ok_or_else(|| {
                FireError::OutOfBounds(format!("lerp weight index {iw} out of bounds"))
            })?;
            *o = lerp_f32(sv, ev, wv);
        }
        return Ok(out);
    }

    let s_bytes = s_buf.as_slice();
    let e_bytes = e_buf.as_slice();
    let w_bytes = w_buf.as_slice();
    let dst_bytes = out.as_mut_slice();

    if start.dtype == DType::F64 {
        for flat in 0..numel {
            let is = s_strides.offset_for_flat(&out_shape, start.offset, flat);
            let ie = e_strides.offset_for_flat(&out_shape, end.offset, flat);
            let iw = w_strides.offset_for_flat(&out_shape, weight.offset, flat);
            let sv = read_f64_at(s_bytes, DType::F64, is)?;
            let ev = read_f64_at(e_bytes, DType::F64, ie)?;
            let wv = read_f64_at(w_bytes, DType::F64, iw)?;
            write_f64_at(dst_bytes, DType::F64, flat, lerp_f64(sv, ev, wv))?;
        }
    } else {
        for flat in 0..numel {
            let is = s_strides.offset_for_flat(&out_shape, start.offset, flat);
            let ie = e_strides.offset_for_flat(&out_shape, end.offset, flat);
            let iw = w_strides.offset_for_flat(&out_shape, weight.offset, flat);
            let sv = read_float_at(s_bytes, start.dtype, is)?;
            let ev = read_float_at(e_bytes, end.dtype, ie)?;
            let wv = read_float_at(w_bytes, weight.dtype, iw)?;
            write_float_at(dst_bytes, start.dtype, flat, lerp_f32(sv, ev, wv))?;
        }
    }
    Ok(out)
}
