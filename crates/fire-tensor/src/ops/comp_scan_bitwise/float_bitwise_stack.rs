use std::sync::Arc;

use fire_backend::{CompFloatBinaryOp, CompIntBinaryOp};
use fire_types::{DType, FireError, FireResult, Shape};

use crate::autograd::{
    is_grad_enabled, no_grad, reduce_grad_to_shape, GradNode, SavedSlot, SavedTensor,
};
use crate::ops::{scalar_const_f64_like, validate_float_dtype, validate_same_device};
use crate::tensor::Tensor;

struct HypotBackward {
    state: SavedSlot<(Tensor, Tensor, SavedTensor, SavedTensor, SavedTensor)>,
}

impl GradNode for HypotBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(a, b, _, _, _)| vec![a.clone(), b.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (a_orig, b_orig, saved_a, saved_b, saved_out) = self.state.get()?;
        let a_saved = saved_a.check_and_get()?;
        let b_saved = saved_b.check_and_get()?;
        let out_saved = saved_out.check_and_get()?;

        let grad_mode = is_grad_enabled();
        let recomputed_out;
        let (a_val, b_val, out_val) = if grad_mode {
            recomputed_out = hypot(a_saved, b_saved)?;
            (a_saved, b_saved, &recomputed_out)
        } else {
            (a_saved, b_saved, out_saved)
        };

        // Matches PyTorch 2.14.1: `da = (a / out) * grad`, `db = (b / out) * grad`
        // (intentionally yielding `NaN` at `(0, 0)`).
        let ga = if a_orig.requires_grad() {
            let raw = a_val.div(out_val)?.mul(grad_output)?;
            Some(reduce_grad_to_shape(&raw, a_orig.shape())?)
        } else {
            None
        };
        let gb = if b_orig.requires_grad() {
            let raw = b_val.div(out_val)?.mul(grad_output)?;
            Some(reduce_grad_to_shape(&raw, b_orig.shape())?)
        } else {
            None
        };
        Ok(vec![ga, gb])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct CopysignBackward {
    state: SavedSlot<(Tensor, Tensor, SavedTensor, SavedTensor)>,
}

impl GradNode for CopysignBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(a, b, _, _)| vec![a.clone(), b.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (a_orig, b_orig, saved_a, saved_out) = self.state.get()?;
        let a_saved = saved_a.check_and_get()?;
        let out_saved = saved_out.check_and_get()?;

        let ga = if a_orig.requires_grad() {
            // Matches PyTorch `FunctionsManual.cpp:103-110`:
            // `where(a == 0, 0, out / a) * grad_output`, yielding `0.0` at `a == ±0.0` and
            // `NaN` at `a == ±inf` or `a == NaN`.
            let ratio = no_grad(|| -> FireResult<Tensor> {
                let one = scalar_const_f64_like(1.0, a_saved)?;
                let zero = scalar_const_f64_like(0.0, a_saved)?;
                let zero_a = a_saved.eq_scalar(0.0)?;
                let safe_a = Tensor::where_cond(&zero_a, &one, a_saved)?;
                Tensor::where_cond(&zero_a, &zero, &out_saved.div(&safe_a)?)
            })?;
            let raw = grad_output.mul(&ratio)?;
            Some(reduce_grad_to_shape(&raw, a_orig.shape())?)
        } else {
            None
        };
        let gb = if b_orig.requires_grad() {
            Some(Tensor::zeros_like(&b_orig)?)
        } else {
            None
        };
        Ok(vec![ga, gb])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct LdexpBackward {
    state: SavedSlot<(Tensor, SavedTensor)>,
}

impl GradNode for LdexpBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(a, _)| vec![a.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (a_orig, saved_b) = self.state.get()?;
        let b_saved = saved_b.check_and_get()?;
        let raw = ldexp(grad_output, b_saved)?;
        let ga = reduce_grad_to_shape(&raw, a_orig.shape())?;
        Ok(vec![Some(ga)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

fn promote_float_pair(
    op: &str,
    a: &Tensor,
    b: &Tensor,
    differentiable: bool,
) -> FireResult<(Tensor, Tensor, DType)> {
    validate_same_device(op, a, b)?;
    validate_float_dtype(op, a)?;
    validate_float_dtype(op, b)?;
    let dt = DType::promote(a.dtype(), b.dtype());
    let cast = |t: &Tensor| -> FireResult<Tensor> {
        if t.dtype() == dt {
            Ok(t.clone())
        } else if differentiable {
            t.to_dtype(dt)
        } else {
            no_grad(|| t.to_dtype(dt))
        }
    };
    Ok((cast(a)?, cast(b)?, dt))
}

fn ensure_int_binary_dtype(op: CompIntBinaryOp, dtype: DType) -> FireResult<()> {
    let ok = match op {
        CompIntBinaryOp::BitwiseAnd | CompIntBinaryOp::BitwiseOr | CompIntBinaryOp::BitwiseXor => {
            dtype.is_integer() || dtype == DType::Bool
        }
        CompIntBinaryOp::Gcd
        | CompIntBinaryOp::Lcm
        | CompIntBinaryOp::BitwiseLeftShift
        | CompIntBinaryOp::BitwiseRightShift => dtype.is_integer(),
    };
    if ok {
        Ok(())
    } else {
        Err(FireError::DTypeMismatch(format!(
            "{op:?} does not support dtype {dtype}"
        )))
    }
}

fn comp_int_binary_impl(
    op: CompIntBinaryOp,
    op_name: &str,
    a: &Tensor,
    b: &Tensor,
) -> FireResult<Tensor> {
    validate_same_device(op_name, a, b)?;
    ensure_int_binary_dtype(op, a.dtype())?;
    ensure_int_binary_dtype(op, b.dtype())?;
    let dt = DType::promote(a.dtype(), b.dtype());
    ensure_int_binary_dtype(op, dt)?;

    let a_p = if a.dtype() == dt {
        a.clone()
    } else {
        no_grad(|| a.to_dtype(dt))?
    };
    let b_p = if b.dtype() == dt {
        b.clone()
    } else {
        no_grad(|| b.to_dtype(dt))?
    };

    let (out_shape, out_buf) = Tensor::with_two_views(&a_p, &b_p, |va, vb| {
        fire_backend::run_comp_int_binary(op, va, vb)
    })?;
    Ok(Tensor::from_storage_buffer(out_buf, out_shape, dt))
}

fn comp_int_scalar_impl(
    op: CompIntBinaryOp,
    op_name: &str,
    a: &Tensor,
    scalar: i64,
    is_shift: bool,
) -> FireResult<Tensor> {
    let dt = a.dtype();
    if !(dt.is_integer() || dt == DType::Bool) {
        return Err(FireError::DTypeMismatch(format!(
            "{op_name}: unsupported dtype {dt}"
        )));
    }
    // PyTorch 2.14.1 uses category-based scalar promotion (`torch.result_type`): an integer scalar
    // promotes `Bool` to `I64` (for shifts or non-{0, 1} values), while integer tensors (`U8`,
    // `I8`, `I32`, `I64`) preserve their dtype via two's-complement wrapping cast (`full_i64`).
    let target_dt = if dt == DType::Bool && (is_shift || (scalar != 0 && scalar != 1)) {
        DType::I64
    } else {
        dt
    };
    ensure_int_binary_dtype(op, target_dt)?;
    let a_work = if dt == target_dt {
        a.clone()
    } else {
        no_grad(|| a.to_dtype(target_dt))?
    };
    let b = Tensor::full_i64(&[], scalar, target_dt, a.device())?;
    comp_int_binary_impl(op, op_name, &a_work, &b)
}

fn atleast_1d(t: &Tensor) -> FireResult<Tensor> {
    if t.rank() == 0 {
        t.unsqueeze(0)
    } else {
        Ok(t.clone())
    }
}

fn atleast_2d(t: &Tensor) -> FireResult<Tensor> {
    match t.rank() {
        0 => t.unsqueeze(0)?.unsqueeze(0),
        1 => t.unsqueeze(0),
        _ => Ok(t.clone()),
    }
}

fn atleast_3d(t: &Tensor) -> FireResult<Tensor> {
    match t.rank() {
        0 => t.unsqueeze(0)?.unsqueeze(0)?.unsqueeze(0),
        1 => t.unsqueeze(0)?.unsqueeze(2),
        2 => t.unsqueeze(2),
        _ => Ok(t.clone()),
    }
}

/// Elementwise broadcasted Euclidean hypotenuse `sqrt(a^2 + b^2)` without overflow/underflow,
/// with PyTorch 2.14.1 exact reverse-mode autograd (`da = (a / out) * grad`, `db = (b / out) * grad`).
pub fn hypot(a: &Tensor, b: &Tensor) -> FireResult<Tensor> {
    let (a_p, b_p, out_dtype) = promote_float_pair("hypot", a, b, true)?;
    let (out_shape, out_buf) = Tensor::with_two_views(&a_p, &b_p, |va, vb| {
        fire_backend::run_comp_float_binary(CompFloatBinaryOp::Hypot, va, vb)
    })?;
    let raw_out = Tensor::from_storage_buffer(out_buf, out_shape, out_dtype);
    if !is_grad_enabled() || !(a_p.requires_grad() || b_p.requires_grad()) {
        return Ok(raw_out);
    }
    let node = HypotBackward {
        state: SavedSlot::new((
            a_p.clone(),
            b_p.clone(),
            SavedTensor::save(&a_p)?,
            SavedTensor::save(&b_p)?,
            SavedTensor::save(&raw_out)?,
        )),
    };
    Ok(raw_out.attach_grad_fn(Arc::new(node)))
}

/// Elementwise broadcasted `copysign(a, b)` copying the sign bit of `b` onto the magnitude of `a`,
/// with PyTorch 2.14.1 reverse-mode autograd (`db = 0`).
pub fn copysign(a: &Tensor, b: &Tensor) -> FireResult<Tensor> {
    let (a_p, b_p, out_dtype) = promote_float_pair("copysign", a, b, true)?;
    let (out_shape, out_buf) = Tensor::with_two_views(&a_p, &b_p, |va, vb| {
        fire_backend::run_comp_float_binary(CompFloatBinaryOp::Copysign, va, vb)
    })?;
    let raw_out = Tensor::from_storage_buffer(out_buf, out_shape, out_dtype);
    if !is_grad_enabled() || !(a_p.requires_grad() || b_p.requires_grad()) {
        return Ok(raw_out);
    }
    let node = CopysignBackward {
        state: SavedSlot::new((
            a_p.clone(),
            b_p.clone(),
            SavedTensor::save(&a_p)?,
            SavedTensor::save(&raw_out)?,
        )),
    };
    Ok(raw_out.attach_grad_fn(Arc::new(node)))
}

/// Elementwise broadcasted next representable floating-point value after `a` toward `b`
/// (non-differentiable, matching `torch.nextafter`).
pub fn nextafter(a: &Tensor, b: &Tensor) -> FireResult<Tensor> {
    let (a_p, b_p, out_dtype) = promote_float_pair("nextafter", a, b, false)?;
    let (out_shape, out_buf) = Tensor::with_two_views(&a_p, &b_p, |va, vb| {
        fire_backend::run_comp_float_binary(CompFloatBinaryOp::Nextafter, va, vb)
    })?;
    Ok(Tensor::from_storage_buffer(out_buf, out_shape, out_dtype))
}

/// Elementwise broadcasted Heaviside step function (`0` for `a < 0`, `values` for `a == 0`,
/// `1` for `a > 0`; non-differentiable, matching `torch.heaviside`).
pub fn heaviside(a: &Tensor, values: &Tensor) -> FireResult<Tensor> {
    let (a_p, v_p, out_dtype) = promote_float_pair("heaviside", a, values, false)?;
    let (out_shape, out_buf) = Tensor::with_two_views(&a_p, &v_p, |va, vv| {
        fire_backend::run_comp_float_binary(CompFloatBinaryOp::Heaviside, va, vv)
    })?;
    Ok(Tensor::from_storage_buffer(out_buf, out_shape, out_dtype))
}

/// Decomposes floating-point tensor `x` into `(mantissa [x.dtype], exponent [DType::I32])`
/// satisfying `x = mantissa * 2^exponent` with `0.5 <= |mantissa| < 1.0`, matching `torch.frexp`.
pub fn frexp(x: &Tensor) -> FireResult<(Tensor, Tensor)> {
    validate_float_dtype("frexp", x)?;
    let (m_buf, e_buf) = x.with_view(fire_backend::run_frexp)?;
    Ok((
        Tensor::from_storage_buffer(m_buf, x.shape().clone(), x.dtype()),
        Tensor::from_storage_buffer(e_buf, x.shape().clone(), DType::I32),
    ))
}

/// Elementwise broadcasted `ldexp(a, b) = a * 2^b` (`a` floating-point, `b` integer/bool),
/// differentiable with respect to `a` (`da = reduce_grad_to_shape(ldexp(grad, b), a.shape())`).
pub fn ldexp(a: &Tensor, b: &Tensor) -> FireResult<Tensor> {
    validate_same_device("ldexp", a, b)?;
    validate_float_dtype("ldexp", a)?;
    let (out_shape, out_buf) = Tensor::with_two_views(a, b, fire_backend::run_ldexp)?;
    let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && a.requires_grad() {
        Some(Arc::new(LdexpBackward {
            state: SavedSlot::new((a.clone(), SavedTensor::save(b)?)),
        }))
    } else {
        None
    };
    Ok(Tensor::from_buffer_with_grad(
        out_buf,
        out_shape,
        a.dtype(),
        grad_fn,
    ))
}

/// Elementwise broadcasted greatest common divisor on integer tensors, matching `torch.gcd`.
pub fn gcd(a: &Tensor, b: &Tensor) -> FireResult<Tensor> {
    comp_int_binary_impl(CompIntBinaryOp::Gcd, "gcd", a, b)
}

/// Elementwise broadcasted least common multiple on integer tensors, matching `torch.lcm`.
pub fn lcm(a: &Tensor, b: &Tensor) -> FireResult<Tensor> {
    comp_int_binary_impl(CompIntBinaryOp::Lcm, "lcm", a, b)
}

/// Elementwise broadcasted bitwise AND on integer or `Bool` tensors, matching `torch.bitwise_and`.
pub fn bitwise_and(a: &Tensor, b: &Tensor) -> FireResult<Tensor> {
    comp_int_binary_impl(CompIntBinaryOp::BitwiseAnd, "bitwise_and", a, b)
}

/// Elementwise broadcasted bitwise OR on integer or `Bool` tensors, matching `torch.bitwise_or`.
pub fn bitwise_or(a: &Tensor, b: &Tensor) -> FireResult<Tensor> {
    comp_int_binary_impl(CompIntBinaryOp::BitwiseOr, "bitwise_or", a, b)
}

/// Elementwise broadcasted bitwise XOR on integer or `Bool` tensors, matching `torch.bitwise_xor`.
pub fn bitwise_xor(a: &Tensor, b: &Tensor) -> FireResult<Tensor> {
    comp_int_binary_impl(CompIntBinaryOp::BitwiseXor, "bitwise_xor", a, b)
}

/// Elementwise bitwise NOT (`!b` on `Bool`, bitwise complement `!x` on integers),
/// matching `torch.bitwise_not`.
pub fn bitwise_not(a: &Tensor) -> FireResult<Tensor> {
    let out_buf = a.with_view(fire_backend::run_bitwise_not)?;
    Ok(Tensor::from_storage_buffer(
        out_buf,
        a.shape().clone(),
        a.dtype(),
    ))
}

/// Elementwise broadcasted bitwise left shift `a << b` on integer tensors,
/// matching `torch.bitwise_left_shift`.
pub fn bitwise_left_shift(a: &Tensor, b: &Tensor) -> FireResult<Tensor> {
    comp_int_binary_impl(
        CompIntBinaryOp::BitwiseLeftShift,
        "bitwise_left_shift",
        a,
        b,
    )
}

/// Elementwise broadcasted bitwise right shift `a >> b` on integer tensors (arithmetic for signed,
/// logical for unsigned `U8`), matching `torch.bitwise_right_shift`.
pub fn bitwise_right_shift(a: &Tensor, b: &Tensor) -> FireResult<Tensor> {
    comp_int_binary_impl(
        CompIntBinaryOp::BitwiseRightShift,
        "bitwise_right_shift",
        a,
        b,
    )
}

/// Elementwise bitwise AND of `a` with scalar integer `scalar` (encoded in `a.dtype()`).
pub fn bitwise_and_scalar(a: &Tensor, scalar: i64) -> FireResult<Tensor> {
    comp_int_scalar_impl(
        CompIntBinaryOp::BitwiseAnd,
        "bitwise_and_scalar",
        a,
        scalar,
        false,
    )
}

/// Elementwise bitwise OR of `a` with scalar integer `scalar` (encoded in `a.dtype()`).
pub fn bitwise_or_scalar(a: &Tensor, scalar: i64) -> FireResult<Tensor> {
    comp_int_scalar_impl(
        CompIntBinaryOp::BitwiseOr,
        "bitwise_or_scalar",
        a,
        scalar,
        false,
    )
}

/// Elementwise bitwise XOR of `a` with scalar integer `scalar` (encoded in `a.dtype()`).
pub fn bitwise_xor_scalar(a: &Tensor, scalar: i64) -> FireResult<Tensor> {
    comp_int_scalar_impl(
        CompIntBinaryOp::BitwiseXor,
        "bitwise_xor_scalar",
        a,
        scalar,
        false,
    )
}

/// Elementwise bitwise left shift `a << scalar` on integer tensors.
pub fn bitwise_left_shift_scalar(a: &Tensor, scalar: i64) -> FireResult<Tensor> {
    comp_int_scalar_impl(
        CompIntBinaryOp::BitwiseLeftShift,
        "bitwise_left_shift_scalar",
        a,
        scalar,
        true,
    )
}

/// Elementwise bitwise right shift `a >> scalar` on integer tensors.
pub fn bitwise_right_shift_scalar(a: &Tensor, scalar: i64) -> FireResult<Tensor> {
    comp_int_scalar_impl(
        CompIntBinaryOp::BitwiseRightShift,
        "bitwise_right_shift_scalar",
        a,
        scalar,
        true,
    )
}

/// Stacks tensors horizontally: promotes 0-D tensors to 1-D, concatenates along `dim = 0` when
/// the first promoted tensor is 1-D, and concatenates along `dim = 1` otherwise (`torch.hstack`).
pub fn hstack(tensors: &[&Tensor]) -> FireResult<Tensor> {
    if tensors.is_empty() {
        return Err(FireError::InvalidArgument(
            "hstack() expects a non-empty list of tensors".into(),
        ));
    }
    let promoted: Vec<Tensor> = tensors
        .iter()
        .map(|&t| atleast_1d(t))
        .collect::<FireResult<_>>()?;
    let cat_dim = if promoted[0].rank() == 1 { 0 } else { 1 };
    let refs: Vec<&Tensor> = promoted.iter().collect();
    Tensor::cat(&refs, cat_dim)
}

/// Stacks tensors vertically (row-wise): promotes 0-D/1-D tensors to 2-D via `atleast_2d` and
/// concatenates along `dim = 0`, matching `torch.vstack`.
pub fn vstack(tensors: &[&Tensor]) -> FireResult<Tensor> {
    if tensors.is_empty() {
        return Err(FireError::InvalidArgument(
            "vstack() expects a non-empty list of tensors".into(),
        ));
    }
    let promoted: Vec<Tensor> = tensors
        .iter()
        .map(|&t| atleast_2d(t))
        .collect::<FireResult<_>>()?;
    let refs: Vec<&Tensor> = promoted.iter().collect();
    Tensor::cat(&refs, 0)
}

/// Stacks tensors depth-wise along the third axis: promotes 0-D -> `[1, 1, 1]`,
/// 1-D `[N]` -> `[1, N, 1]`, and 2-D `[M, N]` -> `[M, N, 1]` via `atleast_3d`, then
/// concatenates along `dim = 2`, matching `torch.dstack`.
pub fn dstack(tensors: &[&Tensor]) -> FireResult<Tensor> {
    if tensors.is_empty() {
        return Err(FireError::InvalidArgument(
            "dstack() expects a non-empty list of tensors".into(),
        ));
    }
    let promoted: Vec<Tensor> = tensors
        .iter()
        .map(|&t| atleast_3d(t))
        .collect::<FireResult<_>>()?;
    let refs: Vec<&Tensor> = promoted.iter().collect();
    Tensor::cat(&refs, 2)
}

/// Stacks tensors column-wise: promotes 0-D -> `[1, 1]` and 1-D `[N]` -> `[N, 1]`, leaving
/// 2-D+ tensors unchanged, then concatenates along `dim = 1`, matching `torch.column_stack`.
pub fn column_stack(tensors: &[&Tensor]) -> FireResult<Tensor> {
    if tensors.is_empty() {
        return Err(FireError::InvalidArgument(
            "column_stack() expects a non-empty list of tensors".into(),
        ));
    }
    let promoted: Vec<Tensor> = tensors
        .iter()
        .map(|&t| match t.rank() {
            0 => t.unsqueeze(0)?.unsqueeze(1),
            1 => t.unsqueeze(1),
            _ => Ok(t.clone()),
        })
        .collect::<FireResult<_>>()?;
    let refs: Vec<&Tensor> = promoted.iter().collect();
    Tensor::cat(&refs, 1)
}

/// Partition specification for [`tensor_split`], matching `torch.tensor_split`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorSplitSpec<'a> {
    /// Split into `n` sections where the first `dim_size % n` sections have size
    /// `dim_size / n + 1` and the remaining sections have size `dim_size / n`.
    Sections(usize),
    /// Split at explicit (possibly negative or out-of-range) boundary indices along `dim`,
    /// yielding `indices.len() + 1` views.
    Indices(&'a [isize]),
}

/// Splits `x` into zero-copy views along `dim` according to `spec`, matching `torch.tensor_split`.
pub fn tensor_split(x: &Tensor, spec: TensorSplitSpec<'_>, dim: isize) -> FireResult<Vec<Tensor>> {
    let d = x.shape().resolve_dim(dim)?;
    let d_i = d as isize;
    let dim_size = x.dims()[d];

    match spec {
        TensorSplitSpec::Sections(sections) => {
            if sections == 0 {
                return Err(FireError::InvalidArgument(
                    "tensor_split(): number of sections must be > 0".into(),
                ));
            }
            let min_size = dim_size / sections;
            let extra = dim_size % sections;
            let mut out = Vec::with_capacity(sections);
            let mut start = 0usize;
            for i in 0..sections {
                let len = if i < extra { min_size + 1 } else { min_size };
                let safe_start = if len == 0 { 0 } else { start };
                out.push(x.narrow(d_i, safe_start, len)?);
                start += len;
            }
            Ok(out)
        }
        TensorSplitSpec::Indices(indices) => {
            let dim_i128 = dim_size as i128;
            let mut out = Vec::with_capacity(indices.len() + 1);
            let mut start = 0usize;
            for &raw in indices {
                let mut resolved = raw as i128;
                if resolved < 0 {
                    resolved += dim_i128;
                }
                let end = resolved.clamp(0, dim_i128) as usize;
                let len = end.saturating_sub(start);
                let safe_start = if len == 0 { 0 } else { start };
                out.push(x.narrow(d_i, safe_start, len)?);
                start = end;
            }
            let tail_len = dim_size.saturating_sub(start);
            let safe_start = if tail_len == 0 { 0 } else { start };
            out.push(x.narrow(d_i, safe_start, tail_len)?);
            Ok(out)
        }
    }
}

/// Rotates `x` by `k * 90` degrees in the plane specified by two distinct axes `dims = [d0, d1]`
/// (positive `k` rotates from `d0` toward `d1`), matching `torch.rot90`.
pub fn rot90(x: &Tensor, k: i64, dims: [isize; 2]) -> FireResult<Tensor> {
    if x.rank() < 2 {
        return Err(FireError::ShapeMismatch(format!(
            "rot90() requires a tensor with at least 2 dimensions, got shape {}",
            x.shape()
        )));
    }
    let d0 = x.shape().resolve_dim(dims[0])?;
    let d1 = x.shape().resolve_dim(dims[1])?;
    if d0 == d1 {
        return Err(FireError::InvalidArgument(format!(
            "rot90(): dims ({}, {}) must be distinct",
            dims[0], dims[1]
        )));
    }
    let d0_i = d0 as isize;
    let d1_i = d1 as isize;
    match k.rem_euclid(4) {
        0 => x.clone_tensor(),
        1 => x.flip(&[d1_i])?.transpose(d0_i, d1_i),
        2 => x.flip(&[d0_i, d1_i]),
        _ => x.transpose(d0_i, d1_i)?.flip(&[d1_i]),
    }
}

/// Broadcasts all `tensors` to their common broadcast shape, returning zero-copy `expand` views
/// sharing each tensor's backing storage, matching `torch.broadcast_tensors`.
pub fn broadcast_tensors(tensors: &[&Tensor]) -> FireResult<Vec<Tensor>> {
    let Some(&first) = tensors.first() else {
        return Ok(Vec::new());
    };
    let mut target = first.shape().clone();
    for &t in &tensors[1..] {
        target = Shape::broadcast(&target, t.shape())?;
    }
    let target_dims = target.dims();
    tensors.iter().map(|&t| t.expand(target_dims)).collect()
}
