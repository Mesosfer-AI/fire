//! CPU kernels for Wave 8 extended losses, activations, and non-constant padding modes.
//!
//! All numeric computations execute in `f64` intermediate precision on CPU so `DType::F64`
//! `gradcheck` achieves full 53-bit precision while `F32`/`F16`/`BF16`/`FP8` match PyTorch 2.14.1.

use std::sync::Arc;

use fire_alloc::{CpuSlabPool, PooledCpuBuffer};
use fire_types::{DType, FireError, FireResult, Shape};

use crate::cpu::{
    ensure_float_dtype, read_f64_at, read_i32_at, require_cpu_buf, try_as_f32_slice, write_f64_at,
};
use crate::dispatch_med::{ExtActivationOp, LossReduction, PadMode, PointwiseLossOp};
use crate::TensorView;

/// Exact PyTorch 2.14.1 IEEE-754 SELU scale constant (`ATen/native/Activation.cpp`).
#[allow(clippy::excessive_precision)]
pub const SELU_SCALE: f64 = 1.0507009873554804934193349852946_f64;
/// Exact PyTorch 2.14.1 IEEE-754 SELU alpha constant (`ATen/native/Activation.cpp`).
#[allow(clippy::excessive_precision)]
pub const SELU_ALPHA: f64 = 1.6732632423543772848170429916717_f64;

/// Exact PyTorch `Loss.cpp` `EPSILON` used in `binary_cross_entropy_backward`.
const BCE_EPSILON: f64 = 1e-12;

#[inline]
fn checked_byte_len(numel: usize, dtype: DType, op: &str) -> FireResult<usize> {
    numel
        .checked_mul(dtype.byte_size())
        .ok_or_else(|| FireError::InvalidArgument(format!("{op}: byte size overflow")))
}

#[inline]
fn read_view_f64(
    view: &TensorView<'_>,
    bytes: &[u8],
    f32_slice: Option<&[f32]>,
    flat: usize,
) -> FireResult<f64> {
    let idx = if view.is_contiguous() {
        view.offset
            .checked_add(flat)
            .ok_or_else(|| FireError::OutOfBounds("Element index overflow".into()))?
    } else {
        view.strides.offset_for_flat(view.shape, view.offset, flat)
    };
    if let Some(s) = f32_slice {
        s.get(idx).copied().map(f64::from).ok_or_else(|| {
            FireError::OutOfBounds(format!("Index {idx} out of bounds for length {}", s.len()))
        })
    } else {
        read_f64_at(bytes, view.dtype, idx)
    }
}

#[inline]
fn read_i64_at(bytes: &[u8], elem_idx: usize) -> FireResult<i64> {
    let start = elem_idx.checked_mul(8).ok_or_else(|| {
        FireError::OutOfBounds(format!("i64 index {elem_idx} overflows byte offset"))
    })?;
    let end = start.checked_add(8).ok_or_else(|| {
        FireError::OutOfBounds(format!("i64 index {elem_idx} overflows byte end"))
    })?;
    let slice = bytes.get(start..end).ok_or_else(|| {
        FireError::OutOfBounds(format!(
            "i64 element index {elem_idx} out of bounds for buffer of {} bytes",
            bytes.len()
        ))
    })?;
    Ok(i64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

#[inline]
fn read_index_i64(view: &TensorView<'_>, bytes: &[u8], flat: usize) -> FireResult<i64> {
    let idx = if view.is_contiguous() {
        view.offset
            .checked_add(flat)
            .ok_or_else(|| FireError::OutOfBounds("Index element offset overflow".into()))?
    } else {
        view.strides.offset_for_flat(view.shape, view.offset, flat)
    };
    match view.dtype {
        DType::I32 => Ok(i64::from(read_i32_at(bytes, idx)?)),
        DType::I64 => read_i64_at(bytes, idx),
        other => Err(FireError::DTypeMismatch(format!(
            "Expected I32 or I64 target tensor, got {other}"
        ))),
    }
}

#[inline]
fn write_buf_f64(out: &mut PooledCpuBuffer, dtype: DType, idx: usize, val: f64) -> FireResult<()> {
    if dtype == DType::F32 {
        let slice = out.as_f32_mut_slice();
        let slot = slice
            .get_mut(idx)
            .ok_or_else(|| FireError::OutOfBounds(format!("Output index {idx} out of bounds")))?;
        *slot = val as f32;
        Ok(())
    } else {
        write_f64_at(out.as_mut_slice(), dtype, idx, val)
    }
}

fn f64_vec_to_cpu_buf(
    pool: &Arc<CpuSlabPool>,
    dtype: DType,
    vals: &[f64],
    op: &str,
) -> FireResult<PooledCpuBuffer> {
    let byte_len = checked_byte_len(vals.len(), dtype, op)?;
    let mut out = pool.alloc_zeroed(byte_len)?;
    if vals.is_empty() {
        return Ok(out);
    }
    if dtype == DType::F32 {
        let dst = out.as_f32_mut_slice();
        for (d, &v) in dst.iter_mut().zip(vals.iter()) {
            *d = v as f32;
        }
        return Ok(out);
    }
    let out_bytes = out.as_mut_slice();
    for (i, &v) in vals.iter().enumerate() {
        write_f64_at(out_bytes, dtype, i, v)?;
    }
    Ok(out)
}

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

#[inline]
fn logaddexp_f64(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        b
    } else if b == f64::NEG_INFINITY {
        a
    } else {
        let m = a.max(b);
        ((a - m).exp() + (b - m).exp()).ln() + m
    }
}

// ============================================================================
// 1. Extended Padding Modes (Constant / Reflect / Replicate / Circular)
// ============================================================================

/// Validates padding arguments and computes the output [`Shape`] for `mode`.
pub(crate) fn validate_pad_mode(
    in_shape: &Shape,
    pad: &[isize],
    mode: PadMode,
) -> FireResult<Shape> {
    if !pad.len().is_multiple_of(2) {
        return Err(FireError::InvalidArgument(format!(
            "pad_with_mode: pad length ({}) must be even",
            pad.len()
        )));
    }
    let ndim_pad = pad.len() / 2;
    let rank = in_shape.rank();
    if mode != PadMode::Constant && !matches!(ndim_pad, 1..=3) {
        return Err(FireError::InvalidArgument(format!(
            "pad_with_mode({mode:?}): pad length must be 2 (1D), 4 (2D), or 6 (3D), got {}",
            pad.len()
        )));
    }
    if ndim_pad > rank {
        return Err(FireError::InvalidArgument(format!(
            "pad_with_mode({mode:?}): pad length ({}) exceeds 2 * input rank ({rank})",
            pad.len()
        )));
    }

    let in_dims = in_shape.dims();
    let mut out_dims = in_dims.to_vec();
    for i in 0..ndim_pad {
        let d = rank - 1 - i;
        let dim_size = in_dims[d];
        let dim_i = dim_size as i128;
        let left = pad[2 * i] as i128;
        let right = pad[2 * i + 1] as i128;

        match mode {
            PadMode::Constant => {
                let crop_l = (-left).max(0);
                let crop_r = (-right).max(0);
                if dim_i - crop_l - crop_r < 0 {
                    return Err(FireError::InvalidArgument(format!(
                        "pad_with_mode(Constant): negative padding ({left}, {right}) exceeds dim {d} size {dim_size}"
                    )));
                }
            }
            PadMode::Reflect => {
                if dim_size == 0 || left >= dim_i || right >= dim_i {
                    return Err(FireError::InvalidArgument(format!(
                        "pad_with_mode(Reflect): requires left ({left}) < dim_size ({dim_size}) and right ({right}) < dim_size ({dim_size}) at dim {d}"
                    )));
                }
            }
            PadMode::Replicate => {
                if dim_size == 0 {
                    return Err(FireError::InvalidArgument(format!(
                        "pad_with_mode(Replicate): requires dim_size >= 1 at dim {d}, got 0"
                    )));
                }
            }
            PadMode::Circular => {
                if dim_size == 0 || left > dim_i || right > dim_i {
                    return Err(FireError::InvalidArgument(format!(
                        "pad_with_mode(Circular): requires dim_size >= 1 and left ({left}) <= {dim_size}, right ({right}) <= {dim_size} at dim {d}"
                    )));
                }
            }
        }

        let new_dim = dim_i + left + right;
        let min_out = match mode {
            PadMode::Reflect | PadMode::Replicate => 1i128,
            PadMode::Constant | PadMode::Circular => 0i128,
        };
        if new_dim < min_out || new_dim > usize::MAX as i128 {
            return Err(FireError::InvalidArgument(format!(
                "pad_with_mode({mode:?}): output size {new_dim} at dim {d} is invalid (must be >= {min_out})"
            )));
        }
        out_dims[d] = new_dim as usize;
    }

    Shape::try_new(&out_dims)
}

/// Maps a 1D output coordinate `out_coord` back to its source input coordinate for `mode`.
#[inline]
pub(crate) fn map_pad_coord(
    out_coord: usize,
    in_dim: usize,
    pad_left: isize,
    mode: PadMode,
) -> Option<usize> {
    let rel = (out_coord as i128) - (pad_left as i128);
    let dim = in_dim as i128;
    match mode {
        PadMode::Constant => {
            if rel < 0 || rel >= dim {
                None
            } else {
                Some(rel as usize)
            }
        }
        PadMode::Reflect => {
            let mapped = if rel < 0 {
                -rel
            } else if rel >= dim {
                2 * (dim - 1) - rel
            } else {
                rel
            };
            Some(mapped as usize)
        }
        PadMode::Replicate => Some(rel.clamp(0, dim - 1) as usize),
        PadMode::Circular => Some(rel.rem_euclid(dim) as usize),
    }
}

/// Packed 3D padding geometry `(outer, in3, out3, pad_left3)`.
pub(crate) type PackedPad3d = (usize, [usize; 3], [usize; 3], [isize; 3]);

/// Packs arbitrary-rank 1D/2D/3D trailing padding parameters into canonical `(outer, in3, out3, pad_left3)`.
pub(crate) fn pack_pad_3d(
    in_shape: &Shape,
    out_shape: &Shape,
    pad: &[isize],
) -> FireResult<PackedPad3d> {
    let ndim_pad = pad.len() / 2;
    let rank = in_shape.rank();
    let leading = rank - ndim_pad;
    let in_dims = in_shape.dims();
    let out_dims = out_shape.dims();

    let mut outer = 1usize;
    for &d in &in_dims[..leading] {
        outer = outer.checked_mul(d).ok_or_else(|| {
            FireError::InvalidArgument("pad_with_mode: outer size overflow".into())
        })?;
    }

    let mut in3 = [1usize; 3];
    let mut out3 = [1usize; 3];
    let mut pl3 = [0isize; 3];
    for i in 0..ndim_pad {
        let slot = 2 - i;
        let dim_idx = rank - 1 - i;
        in3[slot] = in_dims[dim_idx];
        out3[slot] = out_dims[dim_idx];
        pl3[slot] = pad[2 * i];
    }
    Ok((outer, in3, out3, pl3))
}

/// Executes non-constant (or constant) 1D/2D/3D trailing-dimension padding on CPU.
pub(crate) fn run_pad_mode(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    pad: &[isize],
    mode: PadMode,
    value: f64,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    ensure_float_dtype(x.dtype, "pad_with_mode")?;
    if mode == PadMode::Constant {
        return crate::cpu::conv_pool::run_pad(pool, x, pad, value);
    }

    let out_shape = validate_pad_mode(x.shape, pad, mode)?;
    let out_numel = out_shape.numel();
    let out_bytes = checked_byte_len(out_numel, x.dtype, "pad_with_mode")?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if out_numel == 0 {
        return Ok((out_shape, out));
    }

    let src_buf = require_cpu_buf(&x)?;
    let (outer, [id0, id1, id2], [od0, od1, od2], [pl0, pl1, pl2]) =
        pack_pad_3d(x.shape, &out_shape, pad)?;
    let elem_size = x.dtype.byte_size();
    let dense_x = if x.is_contiguous() {
        None
    } else {
        Some(crate::cpu::materialize_contiguous(pool, x)?)
    };
    let (src_bytes, src_base_elem) = match &dense_x {
        Some(buf) => (buf.as_slice(), 0usize),
        None => (src_buf.as_slice(), x.offset),
    };
    let dst_bytes = out.as_mut_slice();

    let in_plane0 = id1
        .checked_mul(id2)
        .ok_or_else(|| FireError::InvalidArgument("pad_with_mode: input stride overflow".into()))?;
    let in_outer_stride = id0.checked_mul(in_plane0).ok_or_else(|| {
        FireError::InvalidArgument("pad_with_mode: input outer stride overflow".into())
    })?;

    let mut dst_idx = 0usize;
    for o in 0..outer {
        let in_o_base = src_base_elem
            .checked_add(o.checked_mul(in_outer_stride).ok_or_else(|| {
                FireError::OutOfBounds("pad_with_mode: input offset overflow".into())
            })?)
            .ok_or_else(|| FireError::OutOfBounds("pad_with_mode: input offset overflow".into()))?;
        for oz in 0..od0 {
            let iz = map_pad_coord(oz, id0, pl0, mode).ok_or_else(|| {
                FireError::InvalidArgument("pad_with_mode: unmapped coordinate".into())
            })?;
            let in_z_base = in_o_base + iz * in_plane0;
            for oy in 0..od1 {
                let iy = map_pad_coord(oy, id1, pl1, mode).ok_or_else(|| {
                    FireError::InvalidArgument("pad_with_mode: unmapped coordinate".into())
                })?;
                let in_y_base = in_z_base + iy * id2;
                for ox in 0..od2 {
                    let ix = map_pad_coord(ox, id2, pl2, mode).ok_or_else(|| {
                        FireError::InvalidArgument("pad_with_mode: unmapped coordinate".into())
                    })?;
                    let src_elem = in_y_base + ix;
                    let s_start = src_elem.checked_mul(elem_size).ok_or_else(|| {
                        FireError::OutOfBounds("pad_with_mode: src byte offset overflow".into())
                    })?;
                    let s_end = s_start.checked_add(elem_size).ok_or_else(|| {
                        FireError::OutOfBounds("pad_with_mode: src byte end overflow".into())
                    })?;
                    let src_slice = src_bytes.get(s_start..s_end).ok_or_else(|| {
                        FireError::OutOfBounds(format!(
                            "pad_with_mode: src bytes {s_start}..{s_end} exceed storage length {}",
                            src_bytes.len()
                        ))
                    })?;
                    let d_start = dst_idx * elem_size;
                    dst_bytes[d_start..d_start + elem_size].copy_from_slice(src_slice);
                    dst_idx += 1;
                }
            }
        }
    }

    Ok((out_shape, out))
}

/// Executes backward pass of `pad_with_mode` on CPU, accumulating mirrored/replicated/wrapped gradients.
pub(crate) fn run_pad_mode_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    in_shape: &Shape,
    pad: &[isize],
    mode: PadMode,
) -> FireResult<PooledCpuBuffer> {
    ensure_float_dtype(grad_out.dtype, "pad_with_mode_backward")?;
    let expected_out = validate_pad_mode(in_shape, pad, mode)?;
    if grad_out.shape != &expected_out {
        return Err(FireError::ShapeMismatch(format!(
            "pad_with_mode_backward: grad_out shape {} does not match expected {expected_out}",
            grad_out.shape
        )));
    }
    if mode == PadMode::Constant {
        let neg_pad: Vec<isize> = pad
            .iter()
            .map(|&p| {
                p.checked_neg().ok_or_else(|| {
                    FireError::InvalidArgument(format!(
                        "pad_with_mode_backward: pad negation overflow for {p}"
                    ))
                })
            })
            .collect::<FireResult<_>>()?;
        let (_, buf) = crate::cpu::conv_pool::run_pad(pool, grad_out, &neg_pad, 0.0)?;
        return Ok(buf);
    }

    let in_numel = in_shape.numel();
    let in_bytes = checked_byte_len(in_numel, grad_out.dtype, "pad_with_mode_backward")?;
    if in_numel == 0 || grad_out.numel() == 0 {
        return pool.alloc_zeroed(in_bytes);
    }

    let go_buf = require_cpu_buf(&grad_out)?;
    let go_f32 = try_as_f32_slice(go_buf, grad_out.dtype);
    let go_bytes = go_buf.as_slice();
    let (outer, [id0, id1, id2], [od0, od1, od2], [pl0, pl1, pl2]) =
        pack_pad_3d(in_shape, &expected_out, pad)?;

    let mut acc = vec![0.0f64; in_numel];
    let in_plane0 = id1.checked_mul(id2).ok_or_else(|| {
        FireError::InvalidArgument("pad_with_mode_backward: input stride overflow".into())
    })?;
    let in_outer_stride = id0.checked_mul(in_plane0).ok_or_else(|| {
        FireError::InvalidArgument("pad_with_mode_backward: input outer stride overflow".into())
    })?;

    let mut go_flat = 0usize;
    for o in 0..outer {
        let in_o_base = o * in_outer_stride;
        for oz in 0..od0 {
            let iz = map_pad_coord(oz, id0, pl0, mode).ok_or_else(|| {
                FireError::InvalidArgument("pad_with_mode_backward: unmapped coordinate".into())
            })?;
            let in_z_base = in_o_base + iz * in_plane0;
            for oy in 0..od1 {
                let iy = map_pad_coord(oy, id1, pl1, mode).ok_or_else(|| {
                    FireError::InvalidArgument("pad_with_mode_backward: unmapped coordinate".into())
                })?;
                let in_y_base = in_z_base + iy * id2;
                for ox in 0..od2 {
                    let ix = map_pad_coord(ox, id2, pl2, mode).ok_or_else(|| {
                        FireError::InvalidArgument(
                            "pad_with_mode_backward: unmapped coordinate".into(),
                        )
                    })?;
                    let gv = read_view_f64(&grad_out, go_bytes, go_f32, go_flat)?;
                    acc[in_y_base + ix] += gv;
                    go_flat += 1;
                }
            }
        }
    }

    f64_vec_to_cpu_buf(pool, grad_out.dtype, &acc, "pad_with_mode_backward")
}

// ============================================================================
// 2. Extended Unary Activations & PReLU
// ============================================================================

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

// ============================================================================
// 3. Pointwise Binary Losses (SmoothL1, Huber, BCE, KLDiv)
// ============================================================================

/// Validates scalar parameter of a pointwise binary loss before device dispatch.
pub(crate) fn validate_pointwise_loss_param(op: PointwiseLossOp, param: f64) -> FireResult<()> {
    match op {
        PointwiseLossOp::SmoothL1 => {
            if param.is_nan() || param <= 0.0 {
                return Err(FireError::InvalidArgument(format!(
                    "smooth_l1_loss kernel requires beta > 0.0, got {param}"
                )));
            }
        }
        PointwiseLossOp::Huber => {
            if param.is_nan() || param <= 0.0 {
                return Err(FireError::InvalidArgument(format!(
                    "huber_loss requires delta > 0.0, got {param}"
                )));
            }
        }
        PointwiseLossOp::BinaryCrossEntropy
        | PointwiseLossOp::KlDiv
        | PointwiseLossOp::KlDivLogTarget => {}
    }
    Ok(())
}

/// Runs elementwise unreduced pointwise loss forward on CPU (`input` and `target` must have equal shape).
pub(crate) fn run_pointwise_loss_elem(
    pool: &Arc<CpuSlabPool>,
    op: PointwiseLossOp,
    input: TensorView<'_>,
    target: TensorView<'_>,
    param: f64,
) -> FireResult<PooledCpuBuffer> {
    ensure_float_dtype(input.dtype, "pointwise_loss")?;
    validate_pointwise_loss_param(op, param)?;
    let numel = input.numel();
    let out_bytes = checked_byte_len(numel, input.dtype, "pointwise_loss")?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if numel == 0 {
        return Ok(out);
    }

    let x_buf = require_cpu_buf(&input)?;
    let t_buf = require_cpu_buf(&target)?;
    let x_f32 = try_as_f32_slice(x_buf, input.dtype);
    let t_f32 = try_as_f32_slice(t_buf, target.dtype);
    let x_bytes = x_buf.as_slice();
    let t_bytes = t_buf.as_slice();

    for flat in 0..numel {
        let x = read_view_f64(&input, x_bytes, x_f32, flat)?;
        let t = read_view_f64(&target, t_bytes, t_f32, flat)?;
        let loss = match op {
            PointwiseLossOp::SmoothL1 => {
                let d = (x - t).abs();
                if d < param {
                    0.5 * d * d / param
                } else {
                    d - 0.5 * param
                }
            }
            PointwiseLossOp::Huber => {
                let d = (x - t).abs();
                if d < param {
                    0.5 * d * d
                } else {
                    param * (d - 0.5 * param)
                }
            }
            PointwiseLossOp::BinaryCrossEntropy => {
                if !(0.0..=1.0).contains(&x) {
                    return Err(FireError::InvalidArgument(format!(
                        "binary_cross_entropy: all elements of input must be in [0, 1], got {x}"
                    )));
                }
                if !(0.0..=1.0).contains(&t) {
                    return Err(FireError::InvalidArgument(format!(
                        "binary_cross_entropy: all elements of target must be in [0, 1], got {t}"
                    )));
                }
                let log_p = x.ln().max(-100.0);
                let log_1mp = (-x).ln_1p().max(-100.0);
                (t - 1.0) * log_1mp - t * log_p
            }
            PointwiseLossOp::KlDiv => {
                if x.is_nan() || t.is_nan() {
                    f64::NAN
                } else if t == 0.0 {
                    0.0
                } else {
                    t * (t.ln() - x)
                }
            }
            PointwiseLossOp::KlDivLogTarget => t.exp() * (t - x),
        };
        write_buf_f64(&mut out, input.dtype, flat, loss)?;
    }

    Ok(out)
}

/// Runs elementwise pointwise loss backward on CPU returning `(Option<grad_input>, Option<grad_target>)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_pointwise_loss_elem_backward(
    pool: &Arc<CpuSlabPool>,
    op: PointwiseLossOp,
    grad_out: TensorView<'_>,
    input: TensorView<'_>,
    target: TensorView<'_>,
    param: f64,
    need_input: bool,
    need_target: bool,
) -> FireResult<(Option<PooledCpuBuffer>, Option<PooledCpuBuffer>)> {
    ensure_float_dtype(input.dtype, "pointwise_loss_backward")?;
    validate_pointwise_loss_param(op, param)?;
    let numel = input.numel();
    let out_bytes = checked_byte_len(numel, input.dtype, "pointwise_loss_backward")?;
    let mut gx_buf = if need_input {
        Some(pool.alloc_zeroed(out_bytes)?)
    } else {
        None
    };
    let mut gt_buf = if need_target {
        Some(pool.alloc_zeroed(out_bytes)?)
    } else {
        None
    };
    if numel == 0 || (!need_input && !need_target) {
        return Ok((gx_buf, gt_buf));
    }

    let g_buf = require_cpu_buf(&grad_out)?;
    let x_buf = require_cpu_buf(&input)?;
    let t_buf = require_cpu_buf(&target)?;
    let g_f32 = try_as_f32_slice(g_buf, grad_out.dtype);
    let x_f32 = try_as_f32_slice(x_buf, input.dtype);
    let t_f32 = try_as_f32_slice(t_buf, target.dtype);
    let g_bytes = g_buf.as_slice();
    let x_bytes = x_buf.as_slice();
    let t_bytes = t_buf.as_slice();

    for flat in 0..numel {
        let g = read_view_f64(&grad_out, g_bytes, g_f32, flat)?;
        let x = read_view_f64(&input, x_bytes, x_f32, flat)?;
        let t = read_view_f64(&target, t_bytes, t_f32, flat)?;

        let (gx, gt) = match op {
            PointwiseLossOp::SmoothL1 => {
                let diff = x - t;
                let d_dx = if diff <= -param {
                    -g
                } else if diff >= param {
                    g
                } else {
                    g * diff / param
                };
                (d_dx, -d_dx)
            }
            PointwiseLossOp::Huber => {
                let diff = x - t;
                let d_dx = if diff <= -param {
                    -g * param
                } else if diff >= param {
                    g * param
                } else {
                    g * diff
                };
                (d_dx, -d_dx)
            }
            PointwiseLossOp::BinaryCrossEntropy => {
                let denom = ((1.0 - x) * x).max(BCE_EPSILON);
                let d_dx = g * (x - t) / denom;
                let d_dt = if need_target {
                    let log_p = x.ln().max(-100.0);
                    let log_1mp = (-x).ln_1p().max(-100.0);
                    g * (log_1mp - log_p)
                } else {
                    0.0
                };
                (d_dx, d_dt)
            }
            PointwiseLossOp::KlDiv => {
                if x.is_nan() || t.is_nan() {
                    (f64::NAN, f64::NAN)
                } else if t == 0.0 {
                    (0.0, 0.0)
                } else {
                    let d_dx = -g * t;
                    let d_dt = if need_target {
                        g * (t.ln() + 1.0 - x)
                    } else {
                        0.0
                    };
                    (d_dx, d_dt)
                }
            }
            PointwiseLossOp::KlDivLogTarget => {
                let et = t.exp();
                let d_dx = -g * et;
                let d_dt = if need_target {
                    g * et * (t - x + 1.0)
                } else {
                    0.0
                };
                (d_dx, d_dt)
            }
        };

        if let Some(ref mut buf) = gx_buf {
            write_buf_f64(buf, input.dtype, flat, gx)?;
        }
        if let Some(ref mut buf) = gt_buf {
            write_buf_f64(buf, target.dtype, flat, gt)?;
        }
    }

    Ok((gx_buf, gt_buf))
}

// ============================================================================
// 4. NLL Loss (1D, 2D, and N-D)
// ============================================================================

/// Canonical layout metadata for `nll_loss` across 1D `[C]`, 2D `[N, C]`, and N-D `[N, C, d1, ...]`.
#[derive(Debug, Clone)]
pub(crate) struct NllLayout {
    pub batch: usize,
    pub classes: usize,
    pub spatial: usize,
    pub out_shape: Shape,
}

/// Validates `nll_loss` input, target, optional class weight, and reduction mode.
pub(crate) fn validate_nll_loss(
    input_shape: &Shape,
    input_dtype: DType,
    target_shape: &Shape,
    target_dtype: DType,
    weight: Option<(&Shape, DType)>,
    reduction: LossReduction,
) -> FireResult<NllLayout> {
    ensure_float_dtype(input_dtype, "nll_loss")?;
    if !matches!(target_dtype, DType::I32 | DType::I64) {
        return Err(FireError::DTypeMismatch(format!(
            "nll_loss: target must be I32 or I64, got {target_dtype}"
        )));
    }
    if reduction == LossReduction::BatchMean {
        return Err(FireError::InvalidArgument(
            "nll_loss: BatchMean reduction is only supported by kl_div".into(),
        ));
    }
    let rank = input_shape.rank();
    if rank == 0 {
        return Err(FireError::ShapeMismatch(
            "nll_loss: expected 1D or higher input tensor, got 0-D".into(),
        ));
    }

    let in_dims = input_shape.dims();
    let (batch, classes, spatial, unreduced_shape) = if rank == 1 {
        let c = in_dims[0];
        let valid_target =
            target_shape.rank() == 0 || (target_shape.rank() == 1 && target_shape.dims()[0] == 1);
        if !valid_target {
            return Err(FireError::ShapeMismatch(format!(
                "nll_loss: 1D input {input_shape} expects 0-D or [1] target, got {target_shape}"
            )));
        }
        (1usize, c, 1usize, Shape::new(&[]))
    } else if rank == 2 {
        let n = in_dims[0];
        let c = in_dims[1];
        if target_shape.dims() != [n] {
            return Err(FireError::ShapeMismatch(format!(
                "nll_loss: 2D input {input_shape} expects target shape [{n}], got {target_shape}"
            )));
        }
        (n, c, 1usize, Shape::new(&[n]))
    } else {
        let n = in_dims[0];
        let c = in_dims[1];
        let mut expected_t = Vec::with_capacity(rank - 1);
        expected_t.push(n);
        expected_t.extend_from_slice(&in_dims[2..]);
        if target_shape.dims() != expected_t.as_slice() {
            return Err(FireError::ShapeMismatch(format!(
                "nll_loss: input {input_shape} expects target shape {expected_t:?}, got {target_shape}"
            )));
        }
        let mut sp = 1usize;
        for &d in &in_dims[2..] {
            sp = sp.checked_mul(d).ok_or_else(|| {
                FireError::InvalidArgument("nll_loss: spatial size overflow".into())
            })?;
        }
        (n, c, sp, Shape::try_new(&expected_t)?)
    };

    if let Some((w_shape, w_dtype)) = weight {
        if w_dtype != input_dtype {
            return Err(FireError::DTypeMismatch(format!(
                "nll_loss: weight dtype ({w_dtype}) must match input dtype ({input_dtype})"
            )));
        }
        if w_shape.rank() != 1 || w_shape.dims()[0] != classes {
            return Err(FireError::ShapeMismatch(format!(
                "nll_loss: weight shape {w_shape} must match [C={classes}]"
            )));
        }
    }

    let out_shape = match reduction {
        LossReduction::None => unreduced_shape,
        LossReduction::Mean | LossReduction::Sum => Shape::new(&[]),
        LossReduction::BatchMean => unreachable!(),
    };

    Ok(NllLayout {
        batch,
        classes,
        spatial,
        out_shape,
    })
}

/// Executes `nll_loss` forward on CPU returning `(out_shape, loss_buf, total_weight_f64_buf)`.
pub(crate) fn run_nll_loss(
    pool: &Arc<CpuSlabPool>,
    input: TensorView<'_>,
    target: TensorView<'_>,
    weight: Option<TensorView<'_>>,
    ignore_index: i64,
    reduction: LossReduction,
) -> FireResult<(Shape, PooledCpuBuffer, PooledCpuBuffer)> {
    let layout = validate_nll_loss(
        input.shape,
        input.dtype,
        target.shape,
        target.dtype,
        weight.as_ref().map(|w| (w.shape, w.dtype)),
        reduction,
    )?;

    let total_positions = layout
        .batch
        .checked_mul(layout.spatial)
        .ok_or_else(|| FireError::InvalidArgument("nll_loss: position count overflow".into()))?;
    let out_numel = layout.out_shape.numel();
    let out_bytes = checked_byte_len(out_numel, input.dtype, "nll_loss")?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    let mut tw_buf = pool.alloc_zeroed(DType::F64.byte_size())?;

    if total_positions == 0 {
        if reduction == LossReduction::Mean {
            write_buf_f64(&mut out, input.dtype, 0, f64::NAN)?;
        }
        write_f64_at(tw_buf.as_mut_slice(), DType::F64, 0, 0.0)?;
        return Ok((layout.out_shape, out, tw_buf));
    }

    let x_buf = require_cpu_buf(&input)?;
    let t_buf = require_cpu_buf(&target)?;
    let x_f32 = try_as_f32_slice(x_buf, input.dtype);
    let x_bytes = x_buf.as_slice();
    let t_bytes = t_buf.as_slice();

    let w_vals: Option<Vec<f64>> = match weight {
        Some(wv) => {
            let wb = require_cpu_buf(&wv)?;
            let wf32 = try_as_f32_slice(wb, wv.dtype);
            let mut v = Vec::with_capacity(layout.classes);
            for c in 0..layout.classes {
                v.push(read_view_f64(&wv, wb.as_slice(), wf32, c)?);
            }
            Some(v)
        }
        None => None,
    };

    let c_spatial = layout
        .classes
        .checked_mul(layout.spatial)
        .ok_or_else(|| FireError::InvalidArgument("nll_loss: stride overflow".into()))?;

    let mut total_loss = 0.0f64;
    let mut total_weight = 0.0f64;

    for n in 0..layout.batch {
        let in_n_base = n * c_spatial;
        let t_n_base = n * layout.spatial;
        for s in 0..layout.spatial {
            let pos = t_n_base + s;
            let tgt = read_index_i64(&target, t_bytes, pos)?;
            if tgt == ignore_index {
                if reduction == LossReduction::None {
                    write_buf_f64(&mut out, input.dtype, pos, 0.0)?;
                }
                continue;
            }
            if tgt < 0 || (tgt as usize) >= layout.classes {
                return Err(FireError::OutOfBounds(format!(
                    "nll_loss: target {tgt} is out of bounds for {} classes",
                    layout.classes
                )));
            }
            let c_idx = tgt as usize;
            let w = w_vals.as_ref().map_or(1.0, |v| v[c_idx]);
            let x_val = read_view_f64(
                &input,
                x_bytes,
                x_f32,
                in_n_base + c_idx * layout.spatial + s,
            )?;
            let elem_loss = -x_val * w;
            if reduction == LossReduction::None {
                write_buf_f64(&mut out, input.dtype, pos, elem_loss)?;
            } else {
                total_loss += elem_loss;
                total_weight += w;
            }
        }
    }

    if reduction == LossReduction::Mean {
        write_buf_f64(&mut out, input.dtype, 0, total_loss / total_weight)?;
    } else if reduction == LossReduction::Sum {
        write_buf_f64(&mut out, input.dtype, 0, total_loss)?;
    }
    write_f64_at(tw_buf.as_mut_slice(), DType::F64, 0, total_weight)?;
    Ok((layout.out_shape, out, tw_buf))
}

/// Executes `nll_loss` backward on CPU, returning `grad_input` of shape `input_shape`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_nll_loss_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    input_shape: &Shape,
    dtype: DType,
    target: TensorView<'_>,
    weight: Option<TensorView<'_>>,
    total_weight: TensorView<'_>,
    ignore_index: i64,
    reduction: LossReduction,
) -> FireResult<PooledCpuBuffer> {
    let layout = validate_nll_loss(
        input_shape,
        dtype,
        target.shape,
        target.dtype,
        weight.as_ref().map(|w| (w.shape, w.dtype)),
        reduction,
    )?;
    if grad_out.dtype != dtype {
        return Err(FireError::DTypeMismatch(format!(
            "nll_loss_backward: grad_out dtype ({}) must match input dtype ({dtype})",
            grad_out.dtype
        )));
    }
    if grad_out.shape != &layout.out_shape {
        return Err(FireError::ShapeMismatch(format!(
            "nll_loss_backward: grad_out shape {} does not match expected {}",
            grad_out.shape, layout.out_shape
        )));
    }
    ensure_float_dtype(total_weight.dtype, "nll_loss_backward")?;
    if total_weight.numel() != 1 {
        return Err(FireError::ShapeMismatch(format!(
            "nll_loss_backward: total_weight must have 1 element, got shape {}",
            total_weight.shape
        )));
    }

    let in_numel = input_shape.numel();
    let in_bytes = checked_byte_len(in_numel, dtype, "nll_loss_backward")?;
    let mut grad_in = pool.alloc_zeroed(in_bytes)?;
    let total_positions = layout.batch.saturating_mul(layout.spatial);
    if in_numel == 0 || total_positions == 0 {
        return Ok(grad_in);
    }

    let go_buf = require_cpu_buf(&grad_out)?;
    let go_f32 = try_as_f32_slice(go_buf, grad_out.dtype);
    let go_bytes = go_buf.as_slice();
    let t_buf = require_cpu_buf(&target)?;
    let t_bytes = t_buf.as_slice();

    let tw_buf = require_cpu_buf(&total_weight)?;
    let tw_val = read_f64_at(tw_buf.as_slice(), total_weight.dtype, total_weight.offset)?;

    let w_vals: Option<Vec<f64>> = match weight {
        Some(wv) => {
            let wb = require_cpu_buf(&wv)?;
            let wf32 = try_as_f32_slice(wb, wv.dtype);
            let mut v = Vec::with_capacity(layout.classes);
            for c in 0..layout.classes {
                v.push(read_view_f64(&wv, wb.as_slice(), wf32, c)?);
            }
            Some(v)
        }
        None => None,
    };

    let c_spatial = layout
        .classes
        .checked_mul(layout.spatial)
        .ok_or_else(|| FireError::InvalidArgument("nll_loss_backward: stride overflow".into()))?;
    let scalar_grad = if reduction == LossReduction::None {
        0.0
    } else {
        let g0 = read_view_f64(&grad_out, go_bytes, go_f32, 0)?;
        if reduction == LossReduction::Mean {
            -g0 / tw_val
        } else {
            -g0
        }
    };

    for n in 0..layout.batch {
        let in_n_base = n * c_spatial;
        let t_n_base = n * layout.spatial;
        for s in 0..layout.spatial {
            let pos = t_n_base + s;
            let tgt = read_index_i64(&target, t_bytes, pos)?;
            if tgt == ignore_index {
                continue;
            }
            if tgt < 0 || (tgt as usize) >= layout.classes {
                return Err(FireError::OutOfBounds(format!(
                    "nll_loss_backward: target {tgt} is out of bounds for {} classes",
                    layout.classes
                )));
            }
            let c_idx = tgt as usize;
            let w = w_vals.as_ref().map_or(1.0, |v| v[c_idx]);
            let val = if reduction == LossReduction::None {
                -w * read_view_f64(&grad_out, go_bytes, go_f32, pos)?
            } else {
                w * scalar_grad
            };
            write_buf_f64(
                &mut grad_in,
                dtype,
                in_n_base + c_idx * layout.spatial + s,
                val,
            )?;
        }
    }

    Ok(grad_in)
}

// ============================================================================
// 5. CTC Loss (Exact PyTorch 2.14.1 LossCTC.cpp forward alpha & backward beta)
// ============================================================================

/// Validated CTC problem geometry (`log_probs [T, N, C]` and `targets` layout).
#[derive(Debug, Clone)]
pub(crate) struct CtcLayout {
    pub max_t: usize,
    pub batch: usize,
    pub classes: usize,
    pub s_len: usize,
    pub tg_batch_offsets: Vec<usize>,
}

/// Validates `ctc_loss` shapes, dtypes, lengths, and `blank` index matching `LossCTC.cpp`.
pub(crate) fn validate_ctc_loss(
    log_probs_shape: &Shape,
    log_probs_dtype: DType,
    targets_shape: &Shape,
    targets_dtype: DType,
    input_lengths: &[usize],
    target_lengths: &[usize],
    blank: usize,
) -> FireResult<CtcLayout> {
    ensure_float_dtype(log_probs_dtype, "ctc_loss")?;
    if !matches!(targets_dtype, DType::I32 | DType::I64) {
        return Err(FireError::DTypeMismatch(format!(
            "ctc_loss: targets must be I32 or I64, got {targets_dtype}"
        )));
    }
    if log_probs_shape.rank() != 3 {
        return Err(FireError::ShapeMismatch(format!(
            "ctc_loss: internal kernel expects 3D [T, N, C] log_probs, got {log_probs_shape}"
        )));
    }
    if log_probs_shape.numel() == 0 {
        return Err(FireError::InvalidArgument(
            "ctc_loss: log_probs tensor must not be empty".into(),
        ));
    }

    let max_t = log_probs_shape.dims()[0];
    let batch = log_probs_shape.dims()[1];
    let classes = log_probs_shape.dims()[2];
    if blank >= classes {
        return Err(FireError::InvalidArgument(format!(
            "ctc_loss: blank ({blank}) must be in 0..{classes}"
        )));
    }
    if input_lengths.len() != batch {
        return Err(FireError::InvalidArgument(format!(
            "ctc_loss: input_lengths len ({}) must match batch size ({batch})",
            input_lengths.len()
        )));
    }
    if target_lengths.len() != batch {
        return Err(FireError::InvalidArgument(format!(
            "ctc_loss: target_lengths len ({}) must match batch size ({batch})",
            target_lengths.len()
        )));
    }
    for (b, &il) in input_lengths.iter().enumerate() {
        if il > max_t {
            return Err(FireError::InvalidArgument(format!(
                "ctc_loss: input_lengths[{b}] ({il}) exceeds log_probs T ({max_t})"
            )));
        }
    }

    let mut tg_batch_offsets = Vec::with_capacity(batch);
    let mut max_target_len = 0usize;
    match targets_shape.rank() {
        1 => {
            let mut pos = 0usize;
            for &tl in target_lengths {
                tg_batch_offsets.push(pos);
                pos = pos.checked_add(tl).ok_or_else(|| {
                    FireError::InvalidArgument("ctc_loss: sum of target_lengths overflows".into())
                })?;
                max_target_len = max_target_len.max(tl);
            }
            if targets_shape.dims()[0] != pos {
                return Err(FireError::ShapeMismatch(format!(
                    "ctc_loss: 1D concatenated targets length ({}) must equal sum(target_lengths) ({pos})",
                    targets_shape.dims()[0]
                )));
            }
        }
        2 => {
            if targets_shape.dims()[0] != batch {
                return Err(FireError::ShapeMismatch(format!(
                    "ctc_loss: 2D targets dim 0 ({}) must match batch size ({batch})",
                    targets_shape.dims()[0]
                )));
            }
            let s_stride = targets_shape.dims()[1];
            for (b, &tl) in target_lengths.iter().enumerate() {
                let off = b.checked_mul(s_stride).ok_or_else(|| {
                    FireError::InvalidArgument("ctc_loss: target offset overflow".into())
                })?;
                tg_batch_offsets.push(off);
                max_target_len = max_target_len.max(tl);
            }
            if s_stride < max_target_len {
                return Err(FireError::ShapeMismatch(format!(
                    "ctc_loss: 2D targets dim 1 ({s_stride}) must be >= max(target_lengths) ({max_target_len})"
                )));
            }
        }
        r => {
            return Err(FireError::ShapeMismatch(format!(
                "ctc_loss: targets must be 1D or 2D, got {r}D ({targets_shape})"
            )));
        }
    }

    let s_len = max_target_len
        .checked_mul(2)
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| {
            FireError::InvalidArgument("ctc_loss: augmented target length overflow".into())
        })?;

    Ok(CtcLayout {
        max_t,
        batch,
        classes,
        s_len,
        tg_batch_offsets,
    })
}

#[inline]
fn ctc_target_prime(targets: &[usize], offset: usize, s: usize, blank: usize) -> usize {
    if s.is_multiple_of(2) {
        blank
    } else {
        targets[offset + (s / 2)]
    }
}

fn decode_ctc_targets_cpu(
    targets: &TensorView<'_>,
    classes: usize,
    layout: &CtcLayout,
    target_lengths: &[usize],
) -> FireResult<Vec<usize>> {
    let t_buf = require_cpu_buf(targets)?;
    let t_bytes = t_buf.as_slice();
    let total = targets.numel();
    let mut vals = vec![0usize; total];
    for (b, &tlen) in target_lengths.iter().enumerate().take(layout.batch) {
        let base = layout.tg_batch_offsets[b];
        for i in 0..tlen {
            let pos = base + i;
            let raw = read_index_i64(targets, t_bytes, pos)?;
            if raw < 0 || (raw as usize) >= classes {
                return Err(FireError::OutOfBounds(format!(
                    "ctc_loss: target label {raw} at batch {b}[{i}] out of range 0..{classes}"
                )));
            }
            vals[pos] = raw as usize;
        }
    }
    Ok(vals)
}

/// Executes CTC forward alpha DP on CPU matching `ATen/native/LossCTC.cpp`.
///
/// Returns `(loss_buf [N] in log_probs.dtype, raw_nll_buf [N] in F64, log_alpha_buf [N, T, 2*Smax+1] in F64)`.
pub(crate) fn run_ctc_loss(
    pool: &Arc<CpuSlabPool>,
    log_probs: TensorView<'_>,
    targets: TensorView<'_>,
    input_lengths: &[usize],
    target_lengths: &[usize],
    blank: usize,
    zero_infinity: bool,
) -> FireResult<(PooledCpuBuffer, PooledCpuBuffer, PooledCpuBuffer)> {
    let layout = validate_ctc_loss(
        log_probs.shape,
        log_probs.dtype,
        targets.shape,
        targets.dtype,
        input_lengths,
        target_lengths,
        blank,
    )?;

    let lp_buf = require_cpu_buf(&log_probs)?;
    let lp_f32 = try_as_f32_slice(lp_buf, log_probs.dtype);
    let lp_bytes = lp_buf.as_slice();
    let tg_vals = decode_ctc_targets_cpu(&targets, layout.classes, &layout, target_lengths)?;

    let alpha_numel = layout
        .batch
        .checked_mul(layout.max_t)
        .and_then(|v| v.checked_mul(layout.s_len))
        .ok_or_else(|| FireError::InvalidArgument("ctc_loss: log_alpha size overflow".into()))?;
    let mut log_alpha = vec![f64::NEG_INFINITY; alpha_numel];
    let mut raw_nll = vec![0.0f64; layout.batch];
    let mut loss_out = vec![0.0f64; layout.batch];

    let nc = layout.batch * layout.classes;
    let alpha_b_stride = layout.max_t * layout.s_len;

    for b in 0..layout.batch {
        let il = input_lengths[b];
        let tl = target_lengths[b];
        let tg_off = layout.tg_batch_offsets[b];
        let a_base = b * alpha_b_stride;

        if il == 0 {
            let nll = if tl == 0 { 0.0 } else { f64::INFINITY };
            raw_nll[b] = nll;
            loss_out[b] = if zero_infinity && nll == f64::INFINITY {
                0.0
            } else {
                nll
            };
            continue;
        }

        let lp_at = |t: usize, c: usize| -> FireResult<f64> {
            read_view_f64(
                &log_probs,
                lp_bytes,
                lp_f32,
                t * nc + b * layout.classes + c,
            )
        };

        log_alpha[a_base] = lp_at(0, blank)?;
        if tl > 0 {
            let c1 = ctc_target_prime(&tg_vals, tg_off, 1, blank);
            log_alpha[a_base + 1] = lp_at(0, c1)?;
        }

        let cur_s_len = 2 * tl + 1;
        for t in 1..il {
            let prev_row = a_base + (t - 1) * layout.s_len;
            let curr_row = a_base + t * layout.s_len;
            for s in 0..cur_s_len {
                let c = ctc_target_prime(&tg_vals, tg_off, s, blank);
                let la1 = log_alpha[prev_row + s];
                let mut lamax = la1;
                let la2 = if s > 0 {
                    let v = log_alpha[prev_row + s - 1];
                    if v > lamax {
                        lamax = v;
                    }
                    v
                } else {
                    f64::NEG_INFINITY
                };
                let la3 = if s > 1 && ctc_target_prime(&tg_vals, tg_off, s - 2, blank) != c {
                    let v = log_alpha[prev_row + s - 2];
                    if v > lamax {
                        lamax = v;
                    }
                    v
                } else {
                    f64::NEG_INFINITY
                };
                if lamax == f64::NEG_INFINITY {
                    lamax = 0.0;
                }
                log_alpha[curr_row + s] =
                    ((la1 - lamax).exp() + (la2 - lamax).exp() + (la3 - lamax).exp()).ln()
                        + lamax
                        + lp_at(t, c)?;
            }
        }

        let last_row = a_base + (il - 1) * layout.s_len;
        let nll = if tl == 0 {
            -log_alpha[last_row]
        } else {
            let l1 = log_alpha[last_row + 2 * tl];
            let l2 = log_alpha[last_row + 2 * tl - 1];
            let m = if l1.max(l2) == f64::NEG_INFINITY {
                0.0
            } else {
                l1.max(l2)
            };
            -(((l1 - m).exp() + (l2 - m).exp()).ln() + m)
        };
        raw_nll[b] = nll;
        loss_out[b] = if zero_infinity && nll == f64::INFINITY {
            0.0
        } else {
            nll
        };
    }

    let loss_buf = f64_vec_to_cpu_buf(pool, log_probs.dtype, &loss_out, "ctc_loss")?;
    let raw_nll_buf = f64_vec_to_cpu_buf(pool, DType::F64, &raw_nll, "ctc_loss")?;
    let log_alpha_buf = f64_vec_to_cpu_buf(pool, DType::F64, &log_alpha, "ctc_loss")?;
    Ok((loss_buf, raw_nll_buf, log_alpha_buf))
}

/// Executes CTC backward beta DP and exact `LossCTC.cpp` gradient accumulation on CPU.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_ctc_loss_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    log_probs: TensorView<'_>,
    targets: TensorView<'_>,
    raw_nll: TensorView<'_>,
    log_alpha: TensorView<'_>,
    input_lengths: &[usize],
    target_lengths: &[usize],
    blank: usize,
    zero_infinity: bool,
) -> FireResult<PooledCpuBuffer> {
    let layout = validate_ctc_loss(
        log_probs.shape,
        log_probs.dtype,
        targets.shape,
        targets.dtype,
        input_lengths,
        target_lengths,
        blank,
    )?;
    if grad_out.dtype != log_probs.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "ctc_loss_backward: grad_out dtype ({}) must match log_probs dtype ({})",
            grad_out.dtype, log_probs.dtype
        )));
    }
    if grad_out.shape.dims() != [layout.batch] {
        return Err(FireError::ShapeMismatch(format!(
            "ctc_loss_backward: grad_out shape {} must match [N={}]",
            grad_out.shape, layout.batch
        )));
    }
    ensure_float_dtype(raw_nll.dtype, "ctc_loss_backward")?;
    ensure_float_dtype(log_alpha.dtype, "ctc_loss_backward")?;
    if raw_nll.shape.dims() != [layout.batch] {
        return Err(FireError::ShapeMismatch(format!(
            "ctc_loss_backward: raw_nll shape {} must match [N={}]",
            raw_nll.shape, layout.batch
        )));
    }
    if log_alpha.shape.dims() != [layout.batch, layout.max_t, layout.s_len] {
        return Err(FireError::ShapeMismatch(format!(
            "ctc_loss_backward: log_alpha shape {} must match [N={}, T={}, S={}]",
            log_alpha.shape, layout.batch, layout.max_t, layout.s_len
        )));
    }

    let go_buf = require_cpu_buf(&grad_out)?;
    let go_f32 = try_as_f32_slice(go_buf, grad_out.dtype);
    let go_bytes = go_buf.as_slice();
    let lp_buf = require_cpu_buf(&log_probs)?;
    let lp_f32 = try_as_f32_slice(lp_buf, log_probs.dtype);
    let lp_bytes = lp_buf.as_slice();
    let nll_buf = require_cpu_buf(&raw_nll)?;
    let nll_f32 = try_as_f32_slice(nll_buf, raw_nll.dtype);
    let nll_bytes = nll_buf.as_slice();
    let alpha_buf = require_cpu_buf(&log_alpha)?;
    let alpha_f32 = try_as_f32_slice(alpha_buf, log_alpha.dtype);
    let alpha_bytes = alpha_buf.as_slice();
    let tg_vals = decode_ctc_targets_cpu(&targets, layout.classes, &layout, target_lengths)?;

    let mut grad_vals = vec![0.0f64; log_probs.numel()];
    let mut grad_batch = vec![f64::NEG_INFINITY; layout.max_t * layout.classes];
    let mut beta_next = vec![f64::NEG_INFINITY; layout.s_len];
    let mut beta_curr = vec![f64::NEG_INFINITY; layout.s_len];

    let nc = layout.batch * layout.classes;
    let alpha_b_stride = layout.max_t * layout.s_len;

    for b in 0..layout.batch {
        let nll = read_view_f64(&raw_nll, nll_bytes, nll_f32, b)?;
        if zero_infinity && nll == f64::INFINITY {
            continue;
        }
        let il = input_lengths[b];
        if il == 0 {
            continue;
        }
        let tl = target_lengths[b];
        let tg_off = layout.tg_batch_offsets[b];
        let a_base = b * alpha_b_stride;
        let cur_s_len = 2 * tl + 1;

        for v in &mut grad_batch[..il * layout.classes] {
            *v = f64::NEG_INFINITY;
        }
        for v in &mut beta_next[..cur_s_len] {
            *v = f64::NEG_INFINITY;
        }

        let lp_at = |t: usize, c: usize| -> FireResult<f64> {
            read_view_f64(
                &log_probs,
                lp_bytes,
                lp_f32,
                t * nc + b * layout.classes + c,
            )
        };
        let alpha_at = |t: usize, s: usize| -> FireResult<f64> {
            read_view_f64(
                &log_alpha,
                alpha_bytes,
                alpha_f32,
                a_base + t * layout.s_len + s,
            )
        };

        // Initialize beta at t = il - 1 (LossCTC.cpp lines 322-338).
        let last_t = il - 1;
        let lb_blank = lp_at(last_t, blank)?;
        beta_next[2 * tl] = lb_blank;
        grad_batch[last_t * layout.classes + blank] = logaddexp_f64(
            grad_batch[last_t * layout.classes + blank],
            alpha_at(last_t, 2 * tl)? + lb_blank,
        );

        if tl > 0 {
            let c_last = ctc_target_prime(&tg_vals, tg_off, 2 * tl - 1, blank);
            let lb_last = lp_at(last_t, c_last)?;
            beta_next[2 * tl - 1] = lb_last;
            let idx = last_t * layout.classes + c_last;
            grad_batch[idx] =
                logaddexp_f64(grad_batch[idx], alpha_at(last_t, 2 * tl - 1)? + lb_last);
        }

        // Backward DP over t = il - 2 down to 0 (LossCTC.cpp lines 341-383).
        for t in (0..last_t).rev() {
            for s in (0..cur_s_len).rev() {
                let c = ctc_target_prime(&tg_vals, tg_off, s, blank);
                let lb1 = beta_next[s];
                let mut lbmax = lb1;
                let lb2 = if s < 2 * tl {
                    let v = beta_next[s + 1];
                    if v > lbmax {
                        lbmax = v;
                    }
                    v
                } else {
                    f64::NEG_INFINITY
                };
                let lb3 = if s + 1 < 2 * tl && ctc_target_prime(&tg_vals, tg_off, s + 2, blank) != c
                {
                    let v = beta_next[s + 2];
                    if v > lbmax {
                        lbmax = v;
                    }
                    v
                } else {
                    f64::NEG_INFINITY
                };
                if lbmax == f64::NEG_INFINITY {
                    lbmax = 0.0;
                }
                let lb = ((lb1 - lbmax).exp() + (lb2 - lbmax).exp() + (lb3 - lbmax).exp()).ln()
                    + lbmax
                    + lp_at(t, c)?;
                beta_curr[s] = lb;
                let lab = alpha_at(t, s)? + lb;
                let idx = t * layout.classes + c;
                grad_batch[idx] = logaddexp_f64(grad_batch[idx], lab);
            }
            std::mem::swap(&mut beta_next, &mut beta_curr);
        }

        // Finalize exact LossCTC.cpp eq (16): (exp(lp) - exp(res + nll - lp)) * gr.
        let gr = read_view_f64(&grad_out, go_bytes, go_f32, b)?;
        for t in 0..il {
            for c in 0..layout.classes {
                let res = grad_batch[t * layout.classes + c];
                let lp = lp_at(t, c)?;
                let g_val = if res == f64::NEG_INFINITY && nll.is_finite() {
                    lp.exp() * gr
                } else {
                    (lp.exp() - (res + nll - lp).exp()) * gr
                };
                grad_vals[t * nc + b * layout.classes + c] = g_val;
            }
        }
    }

    f64_vec_to_cpu_buf(pool, log_probs.dtype, &grad_vals, "ctc_loss_backward")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dispatch_med::{
        run_ctc_loss, run_ctc_loss_backward, run_nll_loss_backward, run_pointwise_loss_elem,
        run_pointwise_loss_elem_backward, run_prelu, run_prelu_backward, LossReduction,
        PointwiseLossOp,
    };
    use crate::StorageBuffer;
    use fire_types::{Device, Strides};

    fn test_devices() -> Vec<Device> {
        let mut devs = vec![Device::Cpu];
        if crate::igpu_is_available() {
            devs.push(Device::Igpu);
        }
        devs
    }

    fn f32_buf(dev: Device, vals: &[f32]) -> FireResult<StorageBuffer> {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        StorageBuffer::from_bytes(dev, &bytes)
    }

    fn f64_buf(dev: Device, vals: &[f64]) -> FireResult<StorageBuffer> {
        let mut bytes = Vec::with_capacity(vals.len() * 8);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        StorageBuffer::from_bytes(dev, &bytes)
    }

    fn i64_buf(dev: Device, vals: &[i64]) -> FireResult<StorageBuffer> {
        let mut bytes = Vec::with_capacity(vals.len() * 8);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        StorageBuffer::from_bytes(dev, &bytes)
    }

    #[test]
    fn prelu_1d_rejects_multi_element_weight_and_accepts_scalar() -> FireResult<()> {
        let sx = Shape::new(&[4]);
        let stx = Strides::contiguous(&sx);
        let sw_bad = Shape::new(&[4]);
        let stw_bad = Strides::contiguous(&sw_bad);
        let sw_ok = Shape::new(&[1]);
        let stw_ok = Strides::contiguous(&sw_ok);

        for dev in test_devices() {
            let x_b = f32_buf(dev, &[-2.0, -1.0, 0.5, 3.0])?;
            let go_b = f32_buf(dev, &[1.0, 1.0, 1.0, 1.0])?;
            let w_bad = f32_buf(dev, &[0.1, 0.2, 0.3, 0.4])?;
            let w_ok = f32_buf(dev, &[0.25])?;

            let vx = TensorView {
                buf: &x_b,
                shape: &sx,
                strides: &stx,
                offset: 0,
                dtype: DType::F32,
            };
            let vgo = TensorView {
                buf: &go_b,
                shape: &sx,
                strides: &stx,
                offset: 0,
                dtype: DType::F32,
            };
            let vw_bad = TensorView {
                buf: &w_bad,
                shape: &sw_bad,
                strides: &stw_bad,
                offset: 0,
                dtype: DType::F32,
            };
            let vw_ok = TensorView {
                buf: &w_ok,
                shape: &sw_ok,
                strides: &stw_ok,
                offset: 0,
                dtype: DType::F32,
            };

            assert!(
                matches!(run_prelu(vx, vw_bad), Err(FireError::ShapeMismatch(_))),
                "1D prelu must reject multi-element weight on {dev:?}"
            );
            assert!(
                matches!(
                    run_prelu_backward(vgo, vx, vw_bad),
                    Err(FireError::ShapeMismatch(_))
                ),
                "1D prelu_backward must reject multi-element weight on {dev:?}"
            );

            let out = run_prelu(vx, vw_ok)?.copy_to_host_f32()?;
            assert_eq!(out, vec![-0.5, -0.25, 0.5, 3.0]);
            let (gx, gw) = run_prelu_backward(vgo, vx, vw_ok)?;
            assert_eq!(gx.copy_to_host_f32()?, vec![0.25, 0.25, 1.0, 1.0]);
            assert_eq!(gw.copy_to_host_f32()?, vec![-3.0]);
        }
        Ok(())
    }

    #[test]
    fn kl_div_negative_target_yields_nan_cpu_and_igpu() -> FireResult<()> {
        let s = Shape::new(&[3]);
        let st = Strides::contiguous(&s);
        for dev in test_devices() {
            let inp = f32_buf(dev, &[-1.0, -1.0, -1.0])?;
            let tgt = f32_buf(dev, &[-0.5, 0.0, 0.5])?;
            let go = f32_buf(dev, &[1.0, 1.0, 1.0])?;

            let vi = TensorView {
                buf: &inp,
                shape: &s,
                strides: &st,
                offset: 0,
                dtype: DType::F32,
            };
            let vt = TensorView {
                buf: &tgt,
                shape: &s,
                strides: &st,
                offset: 0,
                dtype: DType::F32,
            };
            let vgo = TensorView {
                buf: &go,
                shape: &s,
                strides: &st,
                offset: 0,
                dtype: DType::F32,
            };

            let fwd =
                run_pointwise_loss_elem(PointwiseLossOp::KlDiv, vi, vt, 0.0)?.copy_to_host_f32()?;
            assert!(
                fwd[0].is_nan(),
                "kl_div(t<0) forward must be NaN on {dev:?}"
            );
            assert_eq!(fwd[1], 0.0, "kl_div(t==0) forward must be 0.0 on {dev:?}");
            let expected_pos = 0.5f32 * 0.5f32.ln() + 0.5f32;
            assert!((fwd[2] - expected_pos).abs() < 1e-5);

            let (gx, gt) = run_pointwise_loss_elem_backward(
                PointwiseLossOp::KlDiv,
                vgo,
                vi,
                vt,
                0.0,
                true,
                true,
            )?;
            let gx_v = gx
                .ok_or_else(|| FireError::BackendError("missing gx".into()))?
                .copy_to_host_f32()?;
            let gt_v = gt
                .ok_or_else(|| FireError::BackendError("missing gt".into()))?
                .copy_to_host_f32()?;
            assert!((gx_v[0] - 0.5).abs() < 1e-6);
            assert_eq!(gx_v[1], 0.0);
            assert!((gx_v[2] + 0.5).abs() < 1e-6);
            assert!(
                gt_v[0].is_nan(),
                "kl_div(t<0) grad_target must be NaN on {dev:?}"
            );
            assert_eq!(gt_v[1], 0.0);
            assert!((gt_v[2] - (0.5f32.ln() + 2.0)).abs() < 1e-5);
        }
        Ok(())
    }

    #[test]
    fn nll_loss_backward_uses_total_weight_offset_and_validates_numel() -> FireResult<()> {
        let in_shape = Shape::new(&[2, 3]);
        let tgt_shape = Shape::new(&[2]);
        let tgt_st = Strides::contiguous(&tgt_shape);
        let scalar_shape = Shape::new(&[]);
        let scalar_st = Strides::contiguous(&scalar_shape);
        let bad_tw_shape = Shape::new(&[2]);
        let bad_tw_st = Strides::contiguous(&bad_tw_shape);

        for dev in test_devices() {
            let go_b = f32_buf(dev, &[2.0])?;
            let tgt_b = i64_buf(dev, &[1, 2])?;
            // Place real total_weight=4.0 at offset 2, surrounded by sentinel 999.0.
            let tw_b = f32_buf(dev, &[999.0, 999.0, 4.0, 999.0])?;

            let vgo = TensorView {
                buf: &go_b,
                shape: &scalar_shape,
                strides: &scalar_st,
                offset: 0,
                dtype: DType::F32,
            };
            let vtgt = TensorView {
                buf: &tgt_b,
                shape: &tgt_shape,
                strides: &tgt_st,
                offset: 0,
                dtype: DType::I64,
            };
            let vtw_off = TensorView {
                buf: &tw_b,
                shape: &scalar_shape,
                strides: &scalar_st,
                offset: 2,
                dtype: DType::F32,
            };
            let vtw_bad = TensorView {
                buf: &tw_b,
                shape: &bad_tw_shape,
                strides: &bad_tw_st,
                offset: 0,
                dtype: DType::F32,
            };

            assert!(
                matches!(
                    run_nll_loss_backward(
                        vgo,
                        &in_shape,
                        DType::F32,
                        vtgt,
                        None,
                        vtw_bad,
                        -100,
                        LossReduction::Mean,
                    ),
                    Err(FireError::ShapeMismatch(_))
                ),
                "nll_loss_backward must reject total_weight.numel() != 1 on {dev:?}"
            );

            let gx = run_nll_loss_backward(
                vgo,
                &in_shape,
                DType::F32,
                vtgt,
                None,
                vtw_off,
                -100,
                LossReduction::Mean,
            )?
            .copy_to_host_f32()?;
            // Expected -2.0 / 4.0 = -0.5 at (0,1) and (1,2), 0.0 elsewhere.
            assert_eq!(gx, vec![0.0, -0.5, 0.0, 0.0, 0.0, -0.5]);
        }
        Ok(())
    }

    #[test]
    fn ctc_loss_backward_validates_shapes_offsets_targets_and_inf_nll() -> FireResult<()> {
        // [T=3, N=2, C=4] valid log-probs
        let lp_shape = Shape::new(&[3, 2, 4]);
        let lp_st = Strides::contiguous(&lp_shape);
        let lp_vals: Vec<f32> = (0..24).map(|i| -0.8 - 0.1 * ((i % 4) as f32)).collect();
        let go_shape = Shape::new(&[2]);
        let go_st = Strides::contiguous(&go_shape);
        let tg_shape = Shape::new(&[3]);
        let tg_st = Strides::contiguous(&tg_shape);
        let input_lengths = [3usize, 3];
        let target_lengths = [2usize, 1];

        for dev in test_devices() {
            let lp_b = f32_buf(dev, &lp_vals)?;
            let tg_b = i64_buf(dev, &[1, 2, 3])?;
            let go_b = f32_buf(dev, &[1.0, 0.5])?;

            let vlp = TensorView {
                buf: &lp_b,
                shape: &lp_shape,
                strides: &lp_st,
                offset: 0,
                dtype: DType::F32,
            };
            let vtg = TensorView {
                buf: &tg_b,
                shape: &tg_shape,
                strides: &tg_st,
                offset: 0,
                dtype: DType::I64,
            };
            let vgo = TensorView {
                buf: &go_b,
                shape: &go_shape,
                strides: &go_st,
                offset: 0,
                dtype: DType::F32,
            };

            let (_, raw_nll_b, log_alpha_b, alpha_shape, aux_dtype) =
                run_ctc_loss(vlp, vtg, &input_lengths, &target_lengths, 0, false)?;
            let nll_shape = Shape::new(&[2]);
            let nll_st = Strides::contiguous(&nll_shape);
            let alpha_st = Strides::contiguous(&alpha_shape);

            let baseline = run_ctc_loss_backward(
                vgo,
                vlp,
                vtg,
                TensorView {
                    buf: &raw_nll_b,
                    shape: &nll_shape,
                    strides: &nll_st,
                    offset: 0,
                    dtype: aux_dtype,
                },
                TensorView {
                    buf: &log_alpha_b,
                    shape: &alpha_shape,
                    strides: &alpha_st,
                    offset: 0,
                    dtype: aux_dtype,
                },
                &input_lengths,
                &target_lengths,
                0,
                false,
            )?
            .copy_to_host_f32()?;

            // 1) Non-zero storage offsets + non-contiguous stride=2 views for raw_nll and log_alpha.
            let nll_raw_bytes = raw_nll_b.copy_to_host_bytes()?;
            let alpha_raw_bytes = log_alpha_b.copy_to_host_bytes()?;
            let (padded_nll_b, padded_alpha_b) = if aux_dtype == DType::F32 {
                let nll_f32: Vec<f32> = nll_raw_bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&c| f32::from_le_bytes(c))
                    .collect();
                let mut pn = vec![99.0f32, 99.0, 99.0];
                for v in nll_f32 {
                    pn.push(v);
                    pn.push(-77.0);
                }
                let alpha_f32: Vec<f32> = alpha_raw_bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&c| f32::from_le_bytes(c))
                    .collect();
                let mut pa = vec![88.0f32, 88.0];
                for v in alpha_f32 {
                    pa.push(v);
                    pa.push(-66.0);
                }
                (f32_buf(dev, &pn)?, f32_buf(dev, &pa)?)
            } else {
                let nll_f64: Vec<f64> = nll_raw_bytes
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|&c| f64::from_le_bytes(c))
                    .collect();
                let mut pn = vec![99.0f64, 99.0, 99.0];
                for v in nll_f64 {
                    pn.push(v);
                    pn.push(-77.0);
                }
                let alpha_f64: Vec<f64> = alpha_raw_bytes
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|&c| f64::from_le_bytes(c))
                    .collect();
                let mut pa = vec![88.0f64, 88.0];
                for v in alpha_f64 {
                    pa.push(v);
                    pa.push(-66.0);
                }
                (f64_buf(dev, &pn)?, f64_buf(dev, &pa)?)
            };
            let strided_nll_st = Strides::new(&[2]);
            let strided_alpha_st =
                Strides::new(&[alpha_st.as_slice()[0] * 2, alpha_st.as_slice()[1] * 2, 2]);
            let shifted = run_ctc_loss_backward(
                vgo,
                vlp,
                vtg,
                TensorView {
                    buf: &padded_nll_b,
                    shape: &nll_shape,
                    strides: &strided_nll_st,
                    offset: 3,
                    dtype: aux_dtype,
                },
                TensorView {
                    buf: &padded_alpha_b,
                    shape: &alpha_shape,
                    strides: &strided_alpha_st,
                    offset: 2,
                    dtype: aux_dtype,
                },
                &input_lengths,
                &target_lengths,
                0,
                false,
            )?
            .copy_to_host_f32()?;
            for (idx, (&a, &b)) in shifted.iter().zip(&baseline).enumerate() {
                assert!(
                    (a - b).abs() < 1e-6,
                    "offset/strided CTC backward mismatch at {idx} on {dev:?}: {a} vs {b}"
                );
            }

            // 2) Shape mismatches on raw_nll and log_alpha must fail cleanly.
            let bad_nll_shape = Shape::new(&[1]);
            let bad_nll_st = Strides::contiguous(&bad_nll_shape);
            assert!(matches!(
                run_ctc_loss_backward(
                    vgo,
                    vlp,
                    vtg,
                    TensorView {
                        buf: &raw_nll_b,
                        shape: &bad_nll_shape,
                        strides: &bad_nll_st,
                        offset: 0,
                        dtype: aux_dtype,
                    },
                    TensorView {
                        buf: &log_alpha_b,
                        shape: &alpha_shape,
                        strides: &alpha_st,
                        offset: 0,
                        dtype: aux_dtype,
                    },
                    &input_lengths,
                    &target_lengths,
                    0,
                    false,
                ),
                Err(FireError::ShapeMismatch(_))
            ));
            let bad_alpha_shape = Shape::new(&[2, 3, 1]);
            let bad_alpha_st = Strides::contiguous(&bad_alpha_shape);
            assert!(matches!(
                run_ctc_loss_backward(
                    vgo,
                    vlp,
                    vtg,
                    TensorView {
                        buf: &raw_nll_b,
                        shape: &nll_shape,
                        strides: &nll_st,
                        offset: 0,
                        dtype: aux_dtype,
                    },
                    TensorView {
                        buf: &log_alpha_b,
                        shape: &bad_alpha_shape,
                        strides: &bad_alpha_st,
                        offset: 0,
                        dtype: aux_dtype,
                    },
                    &input_lengths,
                    &target_lengths,
                    0,
                    false,
                ),
                Err(FireError::ShapeMismatch(_))
            ));

            // 3) Out-of-bounds target label (<0 or >= classes) must return OutOfBounds.
            for bad_targets in [[1i64, 4, 3], [1i64, -1, 3]] {
                let bad_tg_b = i64_buf(dev, &bad_targets)?;
                let vtg_bad = TensorView {
                    buf: &bad_tg_b,
                    shape: &tg_shape,
                    strides: &tg_st,
                    offset: 0,
                    dtype: DType::I64,
                };
                assert!(
                    matches!(
                        run_ctc_loss_backward(
                            vgo,
                            vlp,
                            vtg_bad,
                            TensorView {
                                buf: &raw_nll_b,
                                shape: &nll_shape,
                                strides: &nll_st,
                                offset: 0,
                                dtype: aux_dtype,
                            },
                            TensorView {
                                buf: &log_alpha_b,
                                shape: &alpha_shape,
                                strides: &alpha_st,
                                offset: 0,
                                dtype: aux_dtype,
                            },
                            &input_lengths,
                            &target_lengths,
                            0,
                            false,
                        ),
                        Err(FireError::OutOfBounds(_))
                    ),
                    "OOB targets {bad_targets:?} must return OutOfBounds on {dev:?}"
                );
            }

            // 4) Infinite nll with zero_infinity=false must yield NaN (not lp.exp() * gr).
            // Target length 2 > input length 1 forces impossible alignment -> raw_nll == +inf.
            let inf_lp_shape = Shape::new(&[2, 1, 3]);
            let inf_lp_st = Strides::contiguous(&inf_lp_shape);
            let inf_lp_b = f32_buf(dev, &[-1.0; 6])?;
            let inf_tg_shape = Shape::new(&[2]);
            let inf_tg_st = Strides::contiguous(&inf_tg_shape);
            let inf_tg_b = i64_buf(dev, &[1, 1])?;
            let inf_go_shape = Shape::new(&[1]);
            let inf_go_st = Strides::contiguous(&inf_go_shape);
            let inf_go_b = f32_buf(dev, &[1.0])?;
            let v_inf_lp = TensorView {
                buf: &inf_lp_b,
                shape: &inf_lp_shape,
                strides: &inf_lp_st,
                offset: 0,
                dtype: DType::F32,
            };
            let v_inf_tg = TensorView {
                buf: &inf_tg_b,
                shape: &inf_tg_shape,
                strides: &inf_tg_st,
                offset: 0,
                dtype: DType::I64,
            };
            let v_inf_go = TensorView {
                buf: &inf_go_b,
                shape: &inf_go_shape,
                strides: &inf_go_st,
                offset: 0,
                dtype: DType::F32,
            };
            let (_, inf_nll, inf_alpha, inf_alpha_s, inf_aux_dt) =
                run_ctc_loss(v_inf_lp, v_inf_tg, &[2], &[2], 0, false)?;
            let inf_alpha_st = Strides::contiguous(&inf_alpha_s);
            let grad_inf = run_ctc_loss_backward(
                v_inf_go,
                v_inf_lp,
                v_inf_tg,
                TensorView {
                    buf: &inf_nll,
                    shape: &inf_go_shape,
                    strides: &inf_go_st,
                    offset: 0,
                    dtype: inf_aux_dt,
                },
                TensorView {
                    buf: &inf_alpha,
                    shape: &inf_alpha_s,
                    strides: &inf_alpha_st,
                    offset: 0,
                    dtype: inf_aux_dt,
                },
                &[2],
                &[2],
                0,
                false,
            )?
            .copy_to_host_f32()?;
            assert!(
                grad_inf.iter().all(|v| v.is_nan()),
                "CTC backward with nll=+inf and zero_infinity=false must yield NaN on {dev:?}, got {grad_inf:?}"
            );
            let grad_zi = run_ctc_loss_backward(
                v_inf_go,
                v_inf_lp,
                v_inf_tg,
                TensorView {
                    buf: &inf_nll,
                    shape: &inf_go_shape,
                    strides: &inf_go_st,
                    offset: 0,
                    dtype: inf_aux_dt,
                },
                TensorView {
                    buf: &inf_alpha,
                    shape: &inf_alpha_s,
                    strides: &inf_alpha_st,
                    offset: 0,
                    dtype: inf_aux_dt,
                },
                &[2],
                &[2],
                0,
                true,
            )?
            .copy_to_host_f32()?;
            assert_eq!(grad_zi, vec![0.0; 6]);
        }
        Ok(())
    }
}
