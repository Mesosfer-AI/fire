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
        UnaryOp::Sin => x64.sin() as f32,
        UnaryOp::Cos => x64.cos() as f32,
        UnaryOp::Square => x * x,
        UnaryOp::Reciprocal => 1.0f32 / x,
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
        UnaryOp::Sin => x.sin(),
        UnaryOp::Cos => x.cos(),
        UnaryOp::Square => x * x,
        UnaryOp::Reciprocal => 1.0 / x,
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

    if x.dtype == DType::F32 && src_buf.len().is_multiple_of(4) {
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

/// Applies PyTorch-compatible scalar `clamp` in `f32` (NaN propagates; `min > max` yields `max`).
#[inline]
fn apply_clamp_f32(x: f32, min: Option<f32>, max: Option<f32>) -> f32 {
    if x.is_nan() {
        return x;
    }
    let mut v = x;
    if let Some(lo) = min {
        if lo.is_nan() {
            return f32::NAN;
        }
        if v < lo {
            v = lo;
        }
    }
    if let Some(hi) = max {
        if hi.is_nan() {
            return f32::NAN;
        }
        if v > hi {
            v = hi;
        }
    }
    v
}

/// Applies PyTorch-compatible scalar `clamp` in native `f64` (NaN propagates; `min > max` yields `max`).
#[inline]
fn apply_clamp_f64(x: f64, min: Option<f64>, max: Option<f64>) -> f64 {
    if x.is_nan() {
        return x;
    }
    let mut v = x;
    if let Some(lo) = min {
        if lo.is_nan() {
            return f64::NAN;
        }
        if v < lo {
            v = lo;
        }
    }
    if let Some(hi) = max {
        if hi.is_nan() {
            return f64::NAN;
        }
        if v > hi {
            v = hi;
        }
    }
    v
}

/// Executes elementwise `clamp(x, min, max)` over any contiguous or strided CPU `TensorView`.
///
/// Matches PyTorch `torch.clamp`: NaNs propagate as NaN, and if `min > max` all non-NaN elements
/// are clamped to `max`.
pub(crate) fn run_clamp(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    min: Option<f64>,
    max: Option<f64>,
) -> FireResult<PooledCpuBuffer> {
    ensure_float_dtype(x.dtype, "clamp")?;
    if min.is_none() && max.is_none() {
        return Err(FireError::InvalidArgument(
            "clamp requires at least one of min or max".into(),
        ));
    }
    let src_buf = require_cpu_buf(&x)?;
    let numel = x.shape.numel();
    let mut out = pool.alloc_zeroed(numel * x.dtype.byte_size())?;
    if numel == 0 {
        return Ok(out);
    }

    if x.dtype == DType::F32 && src_buf.len().is_multiple_of(4) {
        let min_f32 = min.map(|v| v as f32);
        let max_f32 = max.map(|v| v as f32);
        let src = src_buf.as_f32_slice();
        let dst = out.as_f32_mut_slice();
        if x.is_contiguous() {
            let end = x
                .offset
                .checked_add(numel)
                .ok_or_else(|| FireError::OutOfBounds("Offset overflow in clamp op".into()))?;
            if end > src.len() {
                return Err(FireError::OutOfBounds(format!(
                    "Clamp contiguous slice {}..{} exceeds storage length {}",
                    x.offset,
                    end,
                    src.len()
                )));
            }
            for (o, &v) in dst.iter_mut().zip(&src[x.offset..end]) {
                *o = apply_clamp_f32(v, min_f32, max_f32);
            }
        } else {
            for (flat, o) in dst.iter_mut().enumerate() {
                let idx = x.strides.offset_for_flat(x.shape, x.offset, flat);
                let v = *src.get(idx).ok_or_else(|| {
                    FireError::OutOfBounds(format!(
                        "Clamp strided index {idx} out of bounds for length {}",
                        src.len()
                    ))
                })?;
                *o = apply_clamp_f32(v, min_f32, max_f32);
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
            write_f64_at(dst_bytes, DType::F64, flat, apply_clamp_f64(v, min, max))?;
        }
        return Ok(out);
    }

    let min_f32 = min.map(|v| v as f32);
    let max_f32 = max.map(|v| v as f32);
    let src_bytes = src_buf.as_slice();
    let dst_bytes = out.as_mut_slice();
    for flat in 0..numel {
        let idx = if x.is_contiguous() {
            x.offset + flat
        } else {
            x.strides.offset_for_flat(x.shape, x.offset, flat)
        };
        let v = read_float_at(src_bytes, x.dtype, idx)?;
        write_float_at(
            dst_bytes,
            x.dtype,
            flat,
            apply_clamp_f32(v, min_f32, max_f32),
        )?;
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

    if a.dtype == DType::F32 && a_buf.len().is_multiple_of(4) && b_buf.len().is_multiple_of(4) {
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
        let buf = require_cpu_buf(inp)?;
        if inp.shape != out_shape || !inp.is_dense_zero_offset() || !buf.len().is_multiple_of(4) {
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

/// Rounds a scalar `f64` clamp bound to `dtype` representation for exact PyTorch `clamp_backward` parity.
#[inline]
pub(crate) fn quantize_bound_f64(v: f64, dtype: DType) -> f64 {
    match dtype {
        DType::F64 => v,
        DType::F32 => f64::from(v as f32),
        DType::F16 => f64::from(DType::f16_bits_to_f32(DType::f32_to_f16_bits(v as f32))),
        DType::BF16 => f64::from(DType::bf16_bits_to_f32(DType::f32_to_bf16_bits(v as f32))),
        _ => v,
    }
}

/// Executes elementwise `clamp` backward on CPU across all float dtypes (`F32`/`F16`/`BF16`/`F64`).
///
/// Rounds `min`/`max` to `x.dtype` and outputs `grad_out` strictly where `(x > min_q) & (x < max_q)`,
/// else `0.0` (returns all zeros when `min_q >= max_q` or either bound is `NaN`).
pub(crate) fn run_clamp_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    min: Option<f64>,
    max: Option<f64>,
) -> FireResult<PooledCpuBuffer> {
    ensure_float_dtype(x.dtype, "clamp_backward")?;
    if grad_out.dtype != x.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "clamp_backward dtype mismatch: grad_out={} vs x={}",
            grad_out.dtype, x.dtype
        )));
    }
    if grad_out.shape != x.shape {
        return Err(FireError::ShapeMismatch(format!(
            "clamp_backward shape mismatch: grad_out={} vs x={}",
            grad_out.shape, x.shape
        )));
    }
    if min.is_none() && max.is_none() {
        return Err(FireError::InvalidArgument(
            "clamp_backward requires at least one of min or max".into(),
        ));
    }

    let go_buf = require_cpu_buf(&grad_out)?;
    let x_buf = require_cpu_buf(&x)?;
    let numel = x.shape.numel();
    let mut out = pool.alloc_zeroed(numel * x.dtype.byte_size())?;
    if numel == 0 {
        return Ok(out);
    }

    let min_q = min.map(|v| quantize_bound_f64(v, x.dtype));
    let max_q = max.map(|v| quantize_bound_f64(v, x.dtype));
    if min_q.is_some_and(f64::is_nan)
        || max_q.is_some_and(f64::is_nan)
        || matches!((min_q, max_q), (Some(lo), Some(hi)) if lo >= hi)
    {
        return Ok(out);
    }

    let go_bytes = go_buf.as_slice();
    let x_bytes = x_buf.as_slice();
    let dst_bytes = out.as_mut_slice();
    let go_f32 = (grad_out.dtype == DType::F32 && go_buf.len().is_multiple_of(4))
        .then(|| go_buf.as_f32_slice());
    let x_f32 =
        (x.dtype == DType::F32 && x_buf.len().is_multiple_of(4)).then(|| x_buf.as_f32_slice());

    for flat in 0..numel {
        let gx_idx = if grad_out.is_contiguous() {
            grad_out.offset + flat
        } else {
            grad_out
                .strides
                .offset_for_flat(grad_out.shape, grad_out.offset, flat)
        };
        let x_idx = if x.is_contiguous() {
            x.offset + flat
        } else {
            x.strides.offset_for_flat(x.shape, x.offset, flat)
        };
        let xv = match x_f32 {
            Some(s) => f64::from(*s.get(x_idx).ok_or_else(|| {
                FireError::OutOfBounds(format!("clamp_backward x index {x_idx} out of bounds"))
            })?),
            None => read_f64_at(x_bytes, x.dtype, x_idx)?,
        };
        let gv = match go_f32 {
            Some(s) => f64::from(*s.get(gx_idx).ok_or_else(|| {
                FireError::OutOfBounds(format!(
                    "clamp_backward grad_out index {gx_idx} out of bounds"
                ))
            })?),
            None => read_f64_at(go_bytes, grad_out.dtype, gx_idx)?,
        };
        let in_bounds = min_q.is_none_or(|lo| xv > lo) && max_q.is_none_or(|hi| xv < hi);
        let res = if in_bounds { gv } else { 0.0 };
        write_f64_at(dst_bytes, x.dtype, flat, res)?;
    }
    Ok(out)
}

/// Validates and executes analytical unary backward for `Relu`, `Abs`, and `Gelu` on CPU in `f64`.
pub(crate) fn run_unary_backward(
    pool: &Arc<CpuSlabPool>,
    op: UnaryOp,
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
) -> FireResult<PooledCpuBuffer> {
    if !matches!(op, UnaryOp::Relu | UnaryOp::Abs | UnaryOp::Gelu) {
        return Err(FireError::InvalidArgument(format!(
            "unary_backward only supports Relu, Abs, and Gelu; got {op:?}"
        )));
    }
    ensure_float_dtype(x.dtype, "unary_backward")?;
    if grad_out.dtype != x.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "unary_backward dtype mismatch: grad_out={} vs x={}",
            grad_out.dtype, x.dtype
        )));
    }
    if grad_out.shape != x.shape {
        return Err(FireError::ShapeMismatch(format!(
            "unary_backward shape mismatch: grad_out={} vs x={}",
            grad_out.shape, x.shape
        )));
    }

    let go_buf = require_cpu_buf(&grad_out)?;
    let x_buf = require_cpu_buf(&x)?;
    let numel = x.shape.numel();
    let mut out = pool.alloc_zeroed(numel * x.dtype.byte_size())?;
    if numel == 0 {
        return Ok(out);
    }

    const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;
    let go_bytes = go_buf.as_slice();
    let x_bytes = x_buf.as_slice();
    let dst_bytes = out.as_mut_slice();
    let go_f32 = (grad_out.dtype == DType::F32 && go_buf.len().is_multiple_of(4))
        .then(|| go_buf.as_f32_slice());
    let x_f32 =
        (x.dtype == DType::F32 && x_buf.len().is_multiple_of(4)).then(|| x_buf.as_f32_slice());

    for flat in 0..numel {
        let g_idx = if grad_out.is_contiguous() {
            grad_out.offset + flat
        } else {
            grad_out
                .strides
                .offset_for_flat(grad_out.shape, grad_out.offset, flat)
        };
        let x_idx = if x.is_contiguous() {
            x.offset + flat
        } else {
            x.strides.offset_for_flat(x.shape, x.offset, flat)
        };
        let xv = match x_f32 {
            Some(s) => f64::from(*s.get(x_idx).ok_or_else(|| {
                FireError::OutOfBounds(format!("unary_backward x index {x_idx} out of bounds"))
            })?),
            None => read_f64_at(x_bytes, x.dtype, x_idx)?,
        };
        let gv = match go_f32 {
            Some(s) => f64::from(*s.get(g_idx).ok_or_else(|| {
                FireError::OutOfBounds(format!(
                    "unary_backward grad_out index {g_idx} out of bounds"
                ))
            })?),
            None => read_f64_at(go_bytes, grad_out.dtype, g_idx)?,
        };
        let res = match op {
            UnaryOp::Relu => {
                if xv <= 0.0 {
                    0.0
                } else {
                    gv
                }
            }
            UnaryOp::Abs => {
                if xv.is_nan() {
                    f64::NAN
                } else if xv > 0.0 {
                    gv
                } else if xv < 0.0 {
                    -gv
                } else {
                    0.0
                }
            }
            UnaryOp::Gelu => {
                let cdf = 0.5 * (1.0 + erf_f64(xv * std::f64::consts::FRAC_1_SQRT_2));
                let x_pdf = if xv.is_infinite() {
                    0.0
                } else {
                    xv * (-0.5 * xv * xv).exp() * INV_SQRT_2PI
                };
                gv * (cdf + x_pdf)
            }
            _ => unreachable!("validated above"),
        };
        write_f64_at(dst_bytes, x.dtype, flat, res)?;
    }
    Ok(out)
}

#[inline]
fn read_int_or_bool_at(bytes: &[u8], dtype: DType, elem_idx: usize) -> FireResult<i64> {
    let stride = dtype.byte_size();
    let start = elem_idx.checked_mul(stride).ok_or_else(|| {
        FireError::OutOfBounds(format!("cast index {elem_idx} overflows byte offset"))
    })?;
    let end = start.checked_add(stride).ok_or_else(|| {
        FireError::OutOfBounds(format!("cast index {elem_idx} overflows byte end"))
    })?;
    if end > bytes.len() {
        return Err(FireError::OutOfBounds(format!(
            "cast element index {elem_idx} out of bounds for buffer of {} bytes",
            bytes.len()
        )));
    }
    Ok(match dtype {
        DType::I64 => i64::from_le_bytes([
            bytes[start],
            bytes[start + 1],
            bytes[start + 2],
            bytes[start + 3],
            bytes[start + 4],
            bytes[start + 5],
            bytes[start + 6],
            bytes[start + 7],
        ]),
        DType::I32 => i64::from(i32::from_le_bytes([
            bytes[start],
            bytes[start + 1],
            bytes[start + 2],
            bytes[start + 3],
        ])),
        DType::I8 => i64::from(bytes[start] as i8),
        DType::U8 => i64::from(bytes[start]),
        DType::Bool => i64::from(bytes[start] != 0),
        _ => {
            return Err(FireError::DTypeMismatch(format!(
                "Expected integer or Bool dtype, got {dtype}"
            )))
        }
    })
}

#[inline]
fn write_cast_from_f64(bytes: &mut [u8], dtype: DType, idx: usize, v: f64) -> FireResult<()> {
    match dtype {
        DType::F64 | DType::F32 | DType::F16 | DType::BF16 => write_f64_at(bytes, dtype, idx, v),
        DType::I64 => {
            let s = idx * 8;
            bytes[s..s + 8].copy_from_slice(&(v as i64).to_le_bytes());
            Ok(())
        }
        DType::I32 => {
            let s = idx * 4;
            bytes[s..s + 4].copy_from_slice(&(v as i32).to_le_bytes());
            Ok(())
        }
        DType::I8 => {
            bytes[idx] = (v as i8) as u8;
            Ok(())
        }
        DType::U8 => {
            bytes[idx] = v as u8;
            Ok(())
        }
        DType::Bool => {
            bytes[idx] = u8::from(v != 0.0);
            Ok(())
        }
    }
}

#[inline]
fn write_cast_from_i64(bytes: &mut [u8], dtype: DType, idx: usize, v: i64) -> FireResult<()> {
    match dtype {
        DType::F64 | DType::F32 | DType::F16 | DType::BF16 => {
            write_f64_at(bytes, dtype, idx, v as f64)
        }
        DType::I64 => {
            let s = idx * 8;
            bytes[s..s + 8].copy_from_slice(&v.to_le_bytes());
            Ok(())
        }
        DType::I32 => {
            let s = idx * 4;
            bytes[s..s + 4].copy_from_slice(&(v as i32).to_le_bytes());
            Ok(())
        }
        DType::I8 => {
            bytes[idx] = (v as i8) as u8;
            Ok(())
        }
        DType::U8 => {
            bytes[idx] = v as u8;
            Ok(())
        }
        DType::Bool => {
            bytes[idx] = u8::from(v != 0);
            Ok(())
        }
    }
}

/// Casts any CPU `TensorView` (contiguous or strided, any `DType`) into a contiguous `dst_dtype` buffer.
pub(crate) fn run_cast(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    dst_dtype: DType,
) -> FireResult<PooledCpuBuffer> {
    if x.dtype == dst_dtype {
        return crate::cpu::materialize_contiguous(pool, x);
    }
    let src_buf = require_cpu_buf(&x)?;
    let numel = x.shape.numel();
    let out_bytes = numel
        .checked_mul(dst_dtype.byte_size())
        .ok_or_else(|| FireError::OutOfBounds("cast output byte size overflow".into()))?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if numel == 0 {
        return Ok(out);
    }

    let src_bytes = src_buf.as_slice();
    let dst_bytes = out.as_mut_slice();
    let is_contig = x.is_contiguous();

    if x.dtype.is_floating_point() {
        for flat in 0..numel {
            let pos = if is_contig {
                x.offset + flat
            } else {
                x.strides.offset_for_flat(x.shape, x.offset, flat)
            };
            let v = read_f64_at(src_bytes, x.dtype, pos)?;
            write_cast_from_f64(dst_bytes, dst_dtype, flat, v)?;
        }
    } else {
        for flat in 0..numel {
            let pos = if is_contig {
                x.offset + flat
            } else {
                x.strides.offset_for_flat(x.shape, x.offset, flat)
            };
            let v = read_int_or_bool_at(src_bytes, x.dtype, pos)?;
            write_cast_from_i64(dst_bytes, dst_dtype, flat, v)?;
        }
    }
    Ok(out)
}
