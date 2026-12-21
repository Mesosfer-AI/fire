//! CPU kernels for extended unary activations and `PReLU` (forward and analytical backward).

use std::sync::Arc;

use fire_alloc::{CpuSlabPool, PooledCpuBuffer};
use fire_types::{FireError, FireResult, Shape};

use crate::cpu::{ensure_float_dtype, require_cpu_buf, try_as_f32_slice};
use crate::dispatch_med::ExtActivationOp;
use crate::TensorView;

use super::{checked_byte_len, f64_vec_to_cpu_buf, read_view_f64, write_buf_f64};

/// Exact PyTorch 2.14.1 IEEE-754 SELU scale constant (`ATen/native/Activation.cpp`).
#[allow(clippy::excessive_precision)]
pub const SELU_SCALE: f64 = 1.0507009873554804934193349852946_f64;
/// Exact PyTorch 2.14.1 IEEE-754 SELU alpha constant (`ATen/native/Activation.cpp`).
#[allow(clippy::excessive_precision)]
pub const SELU_ALPHA: f64 = 1.6732632423543772848170429916717_f64;

#[inline]
fn stable_sigmoid_f64(x: f64) -> f64 {
    if x.is_nan() {
        f64::NAN
    } else if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn stable_softplus_f64(x: f64) -> f64 {
    if x.is_nan() {
        f64::NAN
    } else if x > 0.0 {
        x + (-x).exp().ln_1p()
    } else {
        x.exp().ln_1p()
    }
}

// Extended Unary Activations & PReLU

/// Validates scalar parameters of an extended activation prior to device dispatch.
pub(crate) fn validate_ext_activation_params(
    op: ExtActivationOp,
    p0: f64,
    p1: f64,
) -> FireResult<()> {
    match op {
        ExtActivationOp::Celu => {
            if p0 == 0.0 || p0.is_nan() {
                return Err(FireError::InvalidArgument(format!(
                    "celu: alpha must be non-zero and non-NaN, got {p0}"
                )));
            }
        }
        ExtActivationOp::Hardtanh => {
            if p0.is_nan() || p1.is_nan() || p0 > p1 {
                return Err(FireError::InvalidArgument(format!(
                    "hardtanh: requires min_val ({p0}) <= max_val ({p1})"
                )));
            }
        }
        ExtActivationOp::Softplus if p0 == 0.0 || p0.is_nan() || p1.is_nan() => {
            return Err(FireError::InvalidArgument(format!(
                "softplus: beta must be non-zero and non-NaN, got beta={p0}, threshold={p1}"
            )));
        }
        _ => {}
    }
    Ok(())
}

#[inline]
fn eval_ext_activation_fwd(op: ExtActivationOp, x: f64, p0: f64, p1: f64) -> f64 {
    match op {
        ExtActivationOp::LeakyRelu => {
            if x > 0.0 {
                x
            } else {
                x * p0
            }
        }
        ExtActivationOp::Elu => {
            if x < 0.0 {
                p0 * x.exp_m1()
            } else {
                x
            }
        }
        ExtActivationOp::Selu => {
            if x < 0.0 {
                (SELU_SCALE * SELU_ALPHA) * x.exp_m1()
            } else {
                SELU_SCALE * x
            }
        }
        ExtActivationOp::Celu => {
            if x < 0.0 {
                p0 * (x / p0).exp_m1()
            } else {
                x
            }
        }
        ExtActivationOp::Mish => {
            if x.is_nan() {
                f64::NAN
            } else if x.is_infinite() {
                if x.is_sign_positive() {
                    f64::INFINITY
                } else {
                    0.0
                }
            } else {
                x * stable_softplus_f64(x).tanh()
            }
        }
        ExtActivationOp::Hardswish => {
            if x <= -3.0 {
                0.0
            } else if x >= 3.0 {
                x
            } else {
                x * (x + 3.0) / 6.0
            }
        }
        ExtActivationOp::Hardsigmoid => {
            if x <= -3.0 {
                0.0
            } else if x >= 3.0 {
                1.0
            } else {
                x / 6.0 + 0.5
            }
        }
        ExtActivationOp::Hardtanh => {
            if x.is_nan() {
                f64::NAN
            } else if x < p0 {
                p0
            } else if x > p1 {
                p1
            } else {
                x
            }
        }
        ExtActivationOp::Softplus => {
            let xb = x * p0;
            if xb > p1 {
                x
            } else {
                stable_softplus_f64(xb) / p0
            }
        }
        ExtActivationOp::Softsign => x / (1.0 + x.abs()),
        ExtActivationOp::LogSigmoid => {
            if x.is_nan() {
                f64::NAN
            } else {
                x.min(0.0) - (-x.abs()).exp().ln_1p()
            }
        }
    }
}

#[inline]
fn eval_ext_activation_bwd(op: ExtActivationOp, g: f64, x: f64, p0: f64, p1: f64) -> f64 {
    match op {
        ExtActivationOp::LeakyRelu => {
            if x > 0.0 {
                g
            } else {
                g * p0
            }
        }
        ExtActivationOp::Elu => {
            if x <= 0.0 {
                g * p0 * x.exp()
            } else {
                g
            }
        }
        ExtActivationOp::Selu => {
            if x <= 0.0 {
                g * (SELU_SCALE * SELU_ALPHA) * x.exp()
            } else {
                g * SELU_SCALE
            }
        }
        ExtActivationOp::Celu => {
            if x <= 0.0 {
                g * (x / p0).exp()
            } else {
                g
            }
        }
        ExtActivationOp::Mish => {
            if x.is_nan() {
                f64::NAN
            } else if x.is_infinite() {
                if x.is_sign_positive() {
                    g
                } else {
                    0.0
                }
            } else {
                let sp = stable_softplus_f64(x);
                let tsp = sp.tanh();
                let sig = stable_sigmoid_f64(x);
                g * (tsp + x * sig * (1.0 - tsp * tsp))
            }
        }
        ExtActivationOp::Hardswish => {
            if x <= -3.0 {
                0.0
            } else if x >= 3.0 {
                g
            } else {
                g * (x / 3.0 + 0.5)
            }
        }
        ExtActivationOp::Hardsigmoid => {
            if x > -3.0 && x < 3.0 {
                g / 6.0
            } else {
                0.0
            }
        }
        ExtActivationOp::Hardtanh => {
            if x <= p0 || x >= p1 {
                0.0
            } else {
                g
            }
        }
        ExtActivationOp::Softplus => {
            let xb = x * p0;
            if xb > p1 {
                g
            } else {
                g * stable_sigmoid_f64(xb)
            }
        }
        ExtActivationOp::Softsign => {
            let denom = 1.0 + x.abs();
            g / (denom * denom)
        }
        ExtActivationOp::LogSigmoid => g * stable_sigmoid_f64(-x),
    }
}

/// Runs an extended unary activation forward kernel on CPU.
pub(crate) fn run_ext_activation(
    pool: &Arc<CpuSlabPool>,
    op: ExtActivationOp,
    x: TensorView<'_>,
    p0: f64,
    p1: f64,
) -> FireResult<PooledCpuBuffer> {
    ensure_float_dtype(x.dtype, "ext_activation")?;
    validate_ext_activation_params(op, p0, p1)?;
    let numel = x.numel();
    let out_bytes = checked_byte_len(numel, x.dtype, "ext_activation")?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if numel == 0 {
        return Ok(out);
    }

    let x_buf = require_cpu_buf(&x)?;
    let x_f32 = try_as_f32_slice(x_buf, x.dtype);
    let x_bytes = x_buf.as_slice();
    for flat in 0..numel {
        let xv = read_view_f64(&x, x_bytes, x_f32, flat)?;
        let yv = eval_ext_activation_fwd(op, xv, p0, p1);
        write_buf_f64(&mut out, x.dtype, flat, yv)?;
    }
    Ok(out)
}

/// Runs an extended unary activation analytical backward kernel on CPU.
pub(crate) fn run_ext_activation_backward(
    pool: &Arc<CpuSlabPool>,
    op: ExtActivationOp,
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    p0: f64,
    p1: f64,
) -> FireResult<PooledCpuBuffer> {
    ensure_float_dtype(x.dtype, "ext_activation_backward")?;
    validate_ext_activation_params(op, p0, p1)?;
    let numel = x.numel();
    let out_bytes = checked_byte_len(numel, x.dtype, "ext_activation_backward")?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if numel == 0 {
        return Ok(out);
    }

    let g_buf = require_cpu_buf(&grad_out)?;
    let x_buf = require_cpu_buf(&x)?;
    let g_f32 = try_as_f32_slice(g_buf, grad_out.dtype);
    let x_f32 = try_as_f32_slice(x_buf, x.dtype);
    let g_bytes = g_buf.as_slice();
    let x_bytes = x_buf.as_slice();
    for flat in 0..numel {
        let gv = read_view_f64(&grad_out, g_bytes, g_f32, flat)?;
        let xv = read_view_f64(&x, x_bytes, x_f32, flat)?;
        let gx = eval_ext_activation_bwd(op, gv, xv, p0, p1);
        write_buf_f64(&mut out, x.dtype, flat, gx)?;
    }
    Ok(out)
}

/// Validates `prelu(x, weight)` shapes and returns `(channels, inner)` where channel index
/// for contiguous element `flat` is `(flat / inner) % channels`.
pub(crate) fn validate_prelu_shapes(
    x_shape: &Shape,
    w_shape: &Shape,
) -> FireResult<(usize, usize)> {
    if w_shape.rank() > 1 {
        return Err(FireError::InvalidArgument(format!(
            "prelu: weight must be 0-D or 1-D, got shape {w_shape}"
        )));
    }
    let w_numel = w_shape.numel();
    let x_rank = x_shape.rank();
    if w_numel == 1 {
        return Ok((1, x_shape.numel().max(1)));
    }
    if x_rank <= 1 {
        return Err(FireError::ShapeMismatch(format!(
            "prelu: expected weight of size 1 for {x_rank}-D input {x_shape}, got {w_shape}"
        )));
    }
    let x_dims = x_shape.dims();
    let c = x_dims[1];
    if w_numel != c {
        return Err(FireError::ShapeMismatch(format!(
            "prelu: weight length ({w_numel}) must be 1 or match channel dim 1 ({c}) of input {x_shape}"
        )));
    }
    let mut inner = 1usize;
    for &d in &x_dims[2..] {
        inner = inner
            .checked_mul(d)
            .ok_or_else(|| FireError::InvalidArgument("prelu: inner size overflow".into()))?;
    }
    Ok((c, inner))
}

/// Runs `prelu(x, weight)` forward on CPU.
pub(crate) fn run_prelu(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    weight: TensorView<'_>,
) -> FireResult<PooledCpuBuffer> {
    ensure_float_dtype(x.dtype, "prelu")?;
    let (channels, inner) = validate_prelu_shapes(x.shape, weight.shape)?;
    let numel = x.numel();
    let out_bytes = checked_byte_len(numel, x.dtype, "prelu")?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if numel == 0 {
        return Ok(out);
    }

    let x_buf = require_cpu_buf(&x)?;
    let w_buf = require_cpu_buf(&weight)?;
    let x_f32 = try_as_f32_slice(x_buf, x.dtype);
    let w_f32 = try_as_f32_slice(w_buf, weight.dtype);
    let mut w_vals = Vec::with_capacity(channels);
    for c in 0..channels {
        w_vals.push(read_view_f64(&weight, w_buf.as_slice(), w_f32, c)?);
    }

    let x_bytes = x_buf.as_slice();
    for flat in 0..numel {
        let c = (flat / inner) % channels;
        let xv = read_view_f64(&x, x_bytes, x_f32, flat)?;
        let yv = if xv > 0.0 { xv } else { w_vals[c] * xv };
        write_buf_f64(&mut out, x.dtype, flat, yv)?;
    }
    Ok(out)
}

/// Runs `prelu` backward on CPU, returning `(grad_x, grad_weight)`.
pub(crate) fn run_prelu_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    weight: TensorView<'_>,
) -> FireResult<(PooledCpuBuffer, PooledCpuBuffer)> {
    ensure_float_dtype(x.dtype, "prelu_backward")?;
    let (channels, inner) = validate_prelu_shapes(x.shape, weight.shape)?;
    let numel = x.numel();
    let w_numel = weight.numel();
    let gx_bytes = checked_byte_len(numel, x.dtype, "prelu_backward")?;
    let gw_bytes = checked_byte_len(w_numel, weight.dtype, "prelu_backward")?;
    if numel == 0 {
        return Ok((pool.alloc_zeroed(gx_bytes)?, pool.alloc_zeroed(gw_bytes)?));
    }

    let g_buf = require_cpu_buf(&grad_out)?;
    let x_buf = require_cpu_buf(&x)?;
    let w_buf = require_cpu_buf(&weight)?;
    let g_f32 = try_as_f32_slice(g_buf, grad_out.dtype);
    let x_f32 = try_as_f32_slice(x_buf, x.dtype);
    let w_f32 = try_as_f32_slice(w_buf, weight.dtype);

    let mut w_vals = Vec::with_capacity(channels);
    for c in 0..channels {
        w_vals.push(read_view_f64(&weight, w_buf.as_slice(), w_f32, c)?);
    }

    let mut grad_x = pool.alloc_zeroed(gx_bytes)?;
    let mut grad_w_acc = vec![0.0f64; w_numel];
    let g_bytes = g_buf.as_slice();
    let x_bytes = x_buf.as_slice();
    for flat in 0..numel {
        let c = (flat / inner) % channels;
        let gv = read_view_f64(&grad_out, g_bytes, g_f32, flat)?;
        let xv = read_view_f64(&x, x_bytes, x_f32, flat)?;
        let gx = if xv > 0.0 {
            gv
        } else {
            grad_w_acc[c] += xv * gv;
            w_vals[c] * gv
        };
        write_buf_f64(&mut grad_x, x.dtype, flat, gx)?;
    }

    let grad_w = f64_vec_to_cpu_buf(pool, weight.dtype, &grad_w_acc, "prelu_backward")?;
    Ok((grad_x, grad_w))
}
