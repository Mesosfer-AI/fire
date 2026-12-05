//! CPU elementwise unary, broadcast binary, and fused pointwise kernels.

use std::sync::Arc;

use fire_alloc::{CpuSlabPool, PooledCpuBuffer};
use fire_types::{DType, FireError, FireResult, Shape, Strides};

use crate::cpu::{
    ensure_float_dtype, read_f64_at, read_float_at, require_cpu_buf, write_f64_at, write_float_at,
};
use crate::{BinaryOp, FusedStep, TensorView, UnaryOp};

/// High-accuracy `erf(x)` via Abramowitz & Stegun formula 7.1.26 (max error `< 1.5e-7`).
#[inline]
pub fn erf_f64(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    const P: f64 = 0.3275911;
    const A1: f64 = 0.254829592;
    const A2: f64 = -0.284496736;
    const A3: f64 = 1.421413741;
    const A4: f64 = -1.453152027;
    const A5: f64 = 1.061405429;
    let t = 1.0 / (1.0 + P * ax);
    let poly = (((((A5 * t + A4) * t) + A3) * t + A2) * t + A1) * t;
    let y = 1.0 - poly * (-ax * ax).exp();
    sign * y
}

/// Applies a scalar unary math operation in `f64`-backed precision where needed for PyTorch parity.
#[inline]
pub fn apply_unary_f32(op: UnaryOp, x: f32) -> f32 {
    let x64 = x as f64;
    match op {
        UnaryOp::Neg => -x,
        UnaryOp::Abs => x.abs(),
        UnaryOp::Exp => x64.exp() as f32,
        UnaryOp::Log => x64.ln() as f32,
        UnaryOp::Sqrt => x64.sqrt() as f32,
        UnaryOp::Rsqrt => (1.0 / x64.sqrt()) as f32,
        UnaryOp::Silu => (x64 / (1.0 + (-x64).exp())) as f32,
        UnaryOp::Gelu => {
            (0.5 * x64 * (1.0 + erf_f64(x64 * std::f64::consts::FRAC_1_SQRT_2))) as f32
        }
        UnaryOp::Relu => {
            if x.is_nan() || x > 0.0 {
                x
            } else {
                0.0
            }
        }
        UnaryOp::Tanh => x64.tanh() as f32,
        UnaryOp::Sigmoid => (1.0 / (1.0 + (-x64).exp())) as f32,
    }
}

/// Applies a scalar binary math operation with PyTorch-compatible NaN propagation.
#[inline]
pub fn apply_binary_f32(op: BinaryOp, a: f32, b: f32) -> f32 {
    match op {
        BinaryOp::Add => a + b,
        BinaryOp::Sub => a - b,
        BinaryOp::Mul => a * b,
        BinaryOp::Div => a / b,
        BinaryOp::Maximum => {
            if a.is_nan() || b.is_nan() {
                f32::NAN
            } else {
                a.max(b)
            }
        }
        BinaryOp::Minimum => {
            if a.is_nan() || b.is_nan() {
                f32::NAN
            } else {
                a.min(b)
            }
        }
    }
}

/// Applies a scalar unary math operation in native 64-bit `f64` precision.
#[inline]
pub fn apply_unary_f64(op: UnaryOp, x: f64) -> f64 {
    match op {
        UnaryOp::Neg => -x,
        UnaryOp::Abs => x.abs(),
        UnaryOp::Exp => x.exp(),
        UnaryOp::Log => x.ln(),
        UnaryOp::Sqrt => x.sqrt(),
        UnaryOp::Rsqrt => 1.0 / x.sqrt(),
        UnaryOp::Silu => x / (1.0 + (-x).exp()),
        UnaryOp::Gelu => 0.5 * x * (1.0 + erf_f64(x * std::f64::consts::FRAC_1_SQRT_2)),
        UnaryOp::Relu => {
            if x.is_nan() || x > 0.0 {
                x
            } else {
                0.0
            }
        }
        UnaryOp::Tanh => x.tanh(),
        UnaryOp::Sigmoid => 1.0 / (1.0 + (-x).exp()),
    }
}

/// Applies a scalar binary math operation in native `f64` precision with NaN propagation.
#[inline]
pub fn apply_binary_f64(op: BinaryOp, a: f64, b: f64) -> f64 {
    match op {
        BinaryOp::Add => a + b,
        BinaryOp::Sub => a - b,
        BinaryOp::Mul => a * b,
        BinaryOp::Div => a / b,
        BinaryOp::Maximum => {
            if a.is_nan() || b.is_nan() {
                f64::NAN
            } else {
                a.max(b)
            }
        }
        BinaryOp::Minimum => {
            if a.is_nan() || b.is_nan() {
                f64::NAN
            } else {
                a.min(b)
            }
        }
    }
}

/// Executes a unary kernel over any contiguous or strided CPU `TensorView`.
pub(crate) fn run_unary(
    pool: &Arc<CpuSlabPool>,
    op: UnaryOp,
    x: TensorView<'_>,
) -> FireResult<PooledCpuBuffer> {
    ensure_float_dtype(x.dtype, "unary")?;
    let src_buf = require_cpu_buf(&x)?;
    let numel = x.shape.numel();
    let mut out = pool.alloc_zeroed(numel * x.dtype.byte_size())?;
    if numel == 0 {
        return Ok(out);
    }

    if x.dtype == DType::F32 {
        let src = src_buf.as_f32_slice();
        let dst = out.as_f32_mut_slice();
        if x.is_contiguous() {
            let end = x
                .offset
                .checked_add(numel)
                .ok_or_else(|| FireError::OutOfBounds("Offset overflow in unary op".into()))?;
            if end > src.len() {
                return Err(FireError::OutOfBounds(format!(
                    "Unary contiguous slice {}..{} exceeds storage length {}",
                    x.offset,
                    end,
                    src.len()
                )));
            }
            for (o, &v) in dst.iter_mut().zip(&src[x.offset..end]) {
                *o = apply_unary_f32(op, v);
            }
        } else {
            for (flat, o) in dst.iter_mut().enumerate() {
                let idx = x.strides.offset_for_flat(x.shape, x.offset, flat);
                let v = *src.get(idx).ok_or_else(|| {
                    FireError::OutOfBounds(format!(
                        "Unary strided index {idx} out of bounds for length {}",
                        src.len()
                    ))
                })?;
                *o = apply_unary_f32(op, v);
            }
        }
        return Ok(out);
    }

    if x.dtype == DType::F64 {
        let src_bytes = src_buf.as_slice();
        let dst_bytes = out.as_mut_slice();
        for flat in 0..numel {
            let idx = if x.is_contiguous() {
                x.offset + flat
            } else {
                x.strides.offset_for_flat(x.shape, x.offset, flat)
            };
            let v = read_f64_at(src_bytes, DType::F64, idx)?;
            write_f64_at(dst_bytes, DType::F64, flat, apply_unary_f64(op, v))?;
        }
        return Ok(out);
    }

    let src_bytes = src_buf.as_slice();
    let dst_bytes = out.as_mut_slice();
    for flat in 0..numel {
        let idx = if x.is_contiguous() {
            x.offset + flat
        } else {
            x.strides.offset_for_flat(x.shape, x.offset, flat)
        };
        let v = read_float_at(src_bytes, x.dtype, idx)?;
        write_float_at(dst_bytes, x.dtype, flat, apply_unary_f32(op, v))?;
    }
    Ok(out)
}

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

    if a.dtype == DType::F32 {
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
        bufs.push(require_cpu_buf(inp)?);
        expanded_strides.push(inp.strides.expand(inp.shape, out_shape)?);
        if inp.shape != out_shape || !inp.is_dense_zero_offset() {
            all_dense_f32 = false;
        }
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
