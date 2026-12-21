//! Complex tensor primitives (`Complex64` / `Complex128`), Wirtinger autograd nodes, and
//! inherent `Tensor` conversion methods.

use std::sync::Arc;

use fire_backend::cpu::fft::{
    dispatch_complex_abs_or_angle_bwd, dispatch_complex_binary, dispatch_complex_pack_or_polar,
    dispatch_complex_unary, ComplexBinaryOp, ComplexUnaryOp,
};
use fire_backend::StorageBuffer;
use fire_types::{DType, Device, FireError, FireResult, Shape, Strides};

use crate::autograd::{
    is_grad_enabled, no_grad, reduce_grad_to_shape, GradNode, SavedSlot, SavedTensor,
};
use crate::ops::validate_same_device;
use crate::tensor::{checked_byte_len, Tensor};

/// Reduces a broadcasted complex gradient tensor back to `target_shape` without CPU fallback on iGPU.
fn reduce_complex_grad_to_shape(grad: &Tensor, target_shape: &Shape) -> FireResult<Tensor> {
    if grad.shape() == target_shape {
        return Ok(grad.clone());
    }
    if !grad.dtype().is_complex() {
        return reduce_grad_to_shape(grad, target_shape);
    }
    let target_dims = target_shape.dims();
    if grad.rank() < target_dims.len() {
        return Err(FireError::ShapeMismatch(format!(
            "Cannot reduce complex gradient shape {} to higher-rank target {}",
            grad.shape(),
            target_shape
        )));
    }
    // Reinterpret complex `[...]` as real `[..., 2]`, reduce leading & broadcasted axes on the
    // real tensor natively (zero iGPU fallback + higher-order differentiable), then view back.
    let mut cur = view_as_real(grad)?;
    let target_real_rank = target_dims.len() + 1;
    while cur.rank() > target_real_rank {
        cur = cur.sum_dim(0, false)?;
    }
    for (dim, &target_size) in target_dims.iter().enumerate() {
        let cur_size = cur.dims()[dim];
        if target_size == 1 && cur_size != 1 {
            cur = cur.sum_dim(dim as isize, true)?;
        } else if target_size != cur_size {
            return Err(FireError::ShapeMismatch(format!(
                "Cannot reduce complex gradient shape {} to target {}",
                grad.shape(),
                target_shape
            )));
        }
    }
    view_as_complex(&cur)
}

/// Promotes a pair of tensors where at least one is complex to a common complex dtype (`Complex64` or `Complex128`).
fn promote_complex_pair(op: &str, a: &Tensor, b: &Tensor) -> FireResult<(Tensor, Tensor, DType)> {
    validate_same_device(op, a, b)?;
    if !a.dtype().is_complex() && !b.dtype().is_complex() {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: requires at least one complex input, got {} and {}",
            a.dtype(),
            b.dtype()
        )));
    }
    let target = DType::promote(a.dtype(), b.dtype());
    if !target.is_complex() {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: cannot promote {} and {} to a complex dtype",
            a.dtype(),
            b.dtype()
        )));
    }
    let convert = |t: &Tensor| -> FireResult<Tensor> {
        if t.dtype() == target {
            return Ok(t.clone());
        }
        let target_real = target.real_dtype();
        if t.dtype().is_complex() {
            let re = real(t)?.to_dtype(target_real)?;
            let im = imag(t)?.to_dtype(target_real)?;
            complex(&re, &im)
        } else if t.dtype().is_floating_point() {
            let re = if t.dtype() == target_real {
                t.clone()
            } else {
                t.to_dtype(target_real)?
            };
            let im = Tensor::zeros(re.dims(), target_real, re.device())?;
            complex(&re, &im)
        } else {
            Err(FireError::DTypeMismatch(format!(
                "{op}: unsupported operand dtype {}",
                t.dtype()
            )))
        }
    };
    Ok((convert(a)?, convert(b)?, target))
}

struct ComplexPackBackward {
    state: SavedSlot<(Tensor, Tensor)>,
}

impl GradNode for ComplexPackBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(r, i)| vec![r.clone(), i.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (re, im) = self.state.get()?;
        let gr = if re.requires_grad() {
            Some(real(grad_output)?)
        } else {
            None
        };
        let gi = if im.requires_grad() {
            Some(imag(grad_output)?)
        } else {
            None
        };
        Ok(vec![gr, gi])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct PolarBackward {
    state: SavedSlot<(Tensor, Tensor, SavedTensor, SavedTensor)>,
}

impl GradNode for PolarBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(abs, ang, _, _)| vec![abs.clone(), ang.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (abs_orig, ang_orig, saved_abs, saved_ang) = self.state.get()?;
        let abs_val = saved_abs.check_and_get()?;
        let ang_val = saved_ang.check_and_get()?;
        let gr = real(grad_output)?;
        let gi = imag(grad_output)?;
        let cos_a = ang_val.cos()?;
        let sin_a = ang_val.sin()?;

        let g_abs = if abs_orig.requires_grad() {
            Some(gr.mul(&cos_a)?.add(&gi.mul(&sin_a)?)?)
        } else {
            None
        };
        let g_ang = if ang_orig.requires_grad() {
            Some(abs_val.mul(&gi.mul(&cos_a)?.sub(&gr.mul(&sin_a)?)?)?)
        } else {
            None
        };
        Ok(vec![g_abs, g_ang])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct ViewAsRealBackward {
    input: SavedSlot<Tensor>,
}

impl GradNode for ViewAsRealBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        Ok(vec![Some(view_as_complex(grad_output)?)])
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

struct ViewAsComplexBackward {
    input: SavedSlot<Tensor>,
}

impl GradNode for ViewAsComplexBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        Ok(vec![Some(view_as_real(grad_output)?)])
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

struct RealPartBackward {
    input: SavedSlot<Tensor>,
}

impl GradNode for RealPartBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let zeros = Tensor::zeros(
            grad_output.dims(),
            grad_output.dtype(),
            grad_output.device(),
        )?;
        Ok(vec![Some(complex(grad_output, &zeros)?)])
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

struct ImagPartBackward {
    input: SavedSlot<Tensor>,
    input_is_complex: bool,
}

impl GradNode for ImagPartBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let zeros = Tensor::zeros(
            grad_output.dims(),
            grad_output.dtype(),
            grad_output.device(),
        )?;
        if self.input_is_complex {
            Ok(vec![Some(complex(&zeros, grad_output)?)])
        } else {
            Ok(vec![Some(zeros)])
        }
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

struct ConjBackward {
    input: SavedSlot<Tensor>,
}

impl GradNode for ConjBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        Ok(vec![Some(conj(grad_output)?)])
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

struct ComplexNegBackward {
    input: SavedSlot<Tensor>,
}

impl GradNode for ComplexNegBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        Ok(vec![Some(complex_neg(grad_output)?)])
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

struct ComplexAbsBackward {
    state: SavedSlot<(Tensor, SavedTensor)>,
}

impl GradNode for ComplexAbsBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(x, _)| vec![x.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (x_orig, saved_x) = self.state.get()?;
        let x_saved = saved_x.check_and_get()?;
        if !is_grad_enabled() {
            let buf = Tensor::with_two_views(grad_output, x_saved, |vg, vx| {
                dispatch_complex_abs_or_angle_bwd(vg, vx, false)
            })?;
            return Ok(vec![Some(Tensor::from_storage_buffer(
                buf,
                x_orig.shape().clone(),
                x_orig.dtype(),
            ))]);
        }
        // Higher-order differentiable path (`create_graph = true`).
        let r = complex_abs(x_saved)?;
        let is_zero = r.eq_scalar(0.0)?;
        let safe_r = r.masked_fill(&is_zero, 1.0)?;
        let scale = grad_output.div(&safe_r)?.masked_fill(&is_zero, 0.0)?;
        let gr = scale.mul(&real(x_saved)?)?;
        let gi = scale.mul(&imag(x_saved)?)?;
        Ok(vec![Some(complex(&gr, &gi)?)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct AngleBackward {
    state: SavedSlot<(Tensor, SavedTensor)>,
    input_is_complex: bool,
}

impl GradNode for AngleBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(x, _)| vec![x.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (x_orig, saved_x) = self.state.get()?;
        let x_saved = saved_x.check_and_get()?;
        if !self.input_is_complex {
            return Ok(vec![Some(Tensor::zeros(
                x_orig.dims(),
                x_orig.dtype(),
                x_orig.device(),
            )?)]);
        }
        if !is_grad_enabled() {
            let buf = Tensor::with_two_views(grad_output, x_saved, |vg, vx| {
                dispatch_complex_abs_or_angle_bwd(vg, vx, true)
            })?;
            return Ok(vec![Some(Tensor::from_storage_buffer(
                buf,
                x_orig.shape().clone(),
                x_orig.dtype(),
            ))]);
        }
        // Higher-order differentiable path (`create_graph = true`).
        let re = real(x_saved)?;
        let im = imag(x_saved)?;
        let r2 = re.square()?.add(&im.square()?)?;
        let is_zero = r2.eq_scalar(0.0)?;
        let safe_r2 = r2.masked_fill(&is_zero, 1.0)?;
        let scale = grad_output.div(&safe_r2)?.masked_fill(&is_zero, 0.0)?;
        let gr = scale.mul(&im)?.neg()?;
        let gi = scale.mul(&re)?;
        Ok(vec![Some(complex(&gr, &gi)?)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct ComplexAddSubBackward {
    state: SavedSlot<(Tensor, Tensor)>,
    is_sub: bool,
}

impl GradNode for ComplexAddSubBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(a, b)| vec![a.clone(), b.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (a, b) = self.state.get()?;
        let ga = if a.requires_grad() {
            Some(reduce_complex_grad_to_shape(grad_output, a.shape())?)
        } else {
            None
        };
        let gb = if b.requires_grad() {
            let g = if self.is_sub {
                complex_neg(grad_output)?
            } else {
                grad_output.clone()
            };
            Some(reduce_complex_grad_to_shape(&g, b.shape())?)
        } else {
            None
        };
        Ok(vec![ga, gb])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct ComplexMulBackward {
    state: SavedSlot<(Tensor, Tensor, Option<SavedTensor>, Option<SavedTensor>)>,
}

impl GradNode for ComplexMulBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(a, b, _, _)| vec![a.clone(), b.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (a, b, saved_a, saved_b) = self.state.get()?;
        let ga = if a.requires_grad() {
            let b_val = saved_b
                .as_ref()
                .ok_or_else(|| {
                    FireError::BackendError("Missing saved rhs in ComplexMulBackward".into())
                })?
                .check_and_get()?;
            let raw = complex_mul(grad_output, &conj(b_val)?)?;
            Some(reduce_complex_grad_to_shape(&raw, a.shape())?)
        } else {
            None
        };
        let gb = if b.requires_grad() {
            let a_val = saved_a
                .as_ref()
                .ok_or_else(|| {
                    FireError::BackendError("Missing saved lhs in ComplexMulBackward".into())
                })?
                .check_and_get()?;
            let raw = complex_mul(grad_output, &conj(a_val)?)?;
            Some(reduce_complex_grad_to_shape(&raw, b.shape())?)
        } else {
            None
        };
        Ok(vec![ga, gb])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct ComplexDivBackward {
    state: SavedSlot<(Tensor, Tensor, Option<SavedTensor>, Option<SavedTensor>)>,
}

impl GradNode for ComplexDivBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(a, b, _, _)| vec![a.clone(), b.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (a, b, saved_a, saved_b) = self.state.get()?;
        let ga = if a.requires_grad() {
            let b_val = saved_b
                .as_ref()
                .ok_or_else(|| {
                    FireError::BackendError("Missing saved rhs in ComplexDivBackward".into())
                })?
                .check_and_get()?;
            let raw = complex_div(grad_output, &conj(b_val)?)?;
            Some(reduce_complex_grad_to_shape(&raw, a.shape())?)
        } else {
            None
        };
        let gb = if b.requires_grad() {
            let a_val = saved_a
                .as_ref()
                .ok_or_else(|| {
                    FireError::BackendError("Missing saved lhs in ComplexDivBackward".into())
                })?
                .check_and_get()?;
            let b_val = saved_b
                .as_ref()
                .ok_or_else(|| {
                    FireError::BackendError("Missing saved rhs in ComplexDivBackward".into())
                })?
                .check_and_get()?;
            // Equivalent to `-grad_out * conj(a / (b * b))` while avoiding `b * b` overflow.
            let g_over_conj_b = complex_div(grad_output, &conj(b_val)?)?;
            let conj_ratio = conj(&complex_div(a_val, b_val)?)?;
            let raw = complex_neg(&complex_mul(&g_over_conj_b, &conj_ratio)?)?;
            Some(reduce_complex_grad_to_shape(&raw, b.shape())?)
        } else {
            None
        };
        Ok(vec![ga, gb])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

/// Constructs a complex tensor from matching-shape real and imaginary parts
/// (`F32 -> Complex64`, `F64 -> Complex128`), matching `torch.complex`.
pub fn complex(real: &Tensor, imag: &Tensor) -> FireResult<Tensor> {
    let (out_dtype, buf) = Tensor::with_two_views(real, imag, |vr, vi| {
        dispatch_complex_pack_or_polar(vr, vi, false)
    })?;
    let grad_fn: Option<Arc<dyn GradNode>> =
        if is_grad_enabled() && (real.requires_grad() || imag.requires_grad()) {
            Some(Arc::new(ComplexPackBackward {
                state: SavedSlot::new((real.clone(), imag.clone())),
            }))
        } else {
            None
        };
    Ok(Tensor::from_buffer_with_grad(
        buf,
        real.shape().clone(),
        out_dtype,
        grad_fn,
    ))
}

/// Constructs a complex tensor from polar coordinates `abs * cos(angle) + i * abs * sin(angle)`
/// (`F32 -> Complex64`, `F64 -> Complex128`), matching `torch.polar`.
pub fn polar(abs: &Tensor, angle: &Tensor) -> FireResult<Tensor> {
    let (out_dtype, buf) = Tensor::with_two_views(abs, angle, |va, vang| {
        dispatch_complex_pack_or_polar(va, vang, true)
    })?;
    let grad_fn: Option<Arc<dyn GradNode>> =
        if is_grad_enabled() && (abs.requires_grad() || angle.requires_grad()) {
            Some(Arc::new(PolarBackward {
                state: SavedSlot::new((
                    abs.clone(),
                    angle.clone(),
                    SavedTensor::save(abs)?,
                    SavedTensor::save(angle)?,
                )),
            }))
        } else {
            None
        };
    Ok(Tensor::from_buffer_with_grad(
        buf,
        abs.shape().clone(),
        out_dtype,
        grad_fn,
    ))
}

/// Zero-copy view of a complex tensor `[...]` (`Complex64`/`Complex128`) as a real tensor
/// `[..., 2]` (`F32`/`F64`), matching `torch.view_as_real`.
pub fn view_as_real(x: &Tensor) -> FireResult<Tensor> {
    let real_dtype = match x.dtype() {
        DType::Complex64 => DType::F32,
        DType::Complex128 => DType::F64,
        other => {
            return Err(FireError::DTypeMismatch(format!(
                "view_as_real() requires a complex tensor, got {other}"
            )));
        }
    };
    let mut new_dims = Vec::with_capacity(x.rank() + 1);
    new_dims.extend_from_slice(x.dims());
    new_dims.push(2);
    let new_shape = Shape::try_new(&new_dims)?;

    let mut new_strides = Vec::with_capacity(x.rank() + 1);
    for &s in x.strides().as_slice() {
        let doubled = s
            .checked_mul(2)
            .ok_or_else(|| FireError::OutOfBounds("view_as_real() stride overflow".into()))?;
        new_strides.push(doubled);
    }
    new_strides.push(1);
    let new_offset = x
        .storage_offset()
        .checked_mul(2)
        .ok_or_else(|| FireError::OutOfBounds("view_as_real() storage offset overflow".into()))?;

    let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && x.requires_grad() {
        Some(Arc::new(ViewAsRealBackward {
            input: SavedSlot::new(x.clone()),
        }))
    } else {
        None
    };
    Ok(x.make_view_tensor_with_dtype(
        new_shape,
        Strides::new(&new_strides),
        new_offset,
        real_dtype,
        grad_fn,
    ))
}

/// Views a real tensor `[..., 2]` (`F32`/`F64`) as a complex tensor `[...]`
/// (`Complex64`/`Complex128`), rejecting last dim != 2 with `InvalidArgument`,
/// matching `torch.view_as_complex`.
pub fn view_as_complex(x: &Tensor) -> FireResult<Tensor> {
    let complex_dtype = match x.dtype() {
        DType::F32 => DType::Complex64,
        DType::F64 => DType::Complex128,
        other => {
            return Err(FireError::DTypeMismatch(format!(
                "view_as_complex() requires F32 or F64 input, got {other}"
            )));
        }
    };
    let dims = x.dims();
    if dims.is_empty() || dims[dims.len() - 1] != 2 {
        return Err(FireError::InvalidArgument(format!(
            "view_as_complex() requires tensor with last dimension == 2, got shape {}",
            x.shape()
        )));
    }
    let out_shape = Shape::try_new(&dims[..dims.len() - 1])?;

    // Check if zero-copy reinterpretation is valid (`last_stride == 1`, even offset & leading strides).
    let strides = x.strides().as_slice();
    let zero_copy_ok = x.storage_offset().is_multiple_of(2)
        && strides[strides.len() - 1] == 1
        && strides[..strides.len() - 1]
            .iter()
            .all(|&s| s.is_multiple_of(2));

    let src = if zero_copy_ok {
        x.clone()
    } else {
        // Always allocate fresh contiguous storage when not zero-copy (`contiguous()` can return
        // `x.clone()` when `is_dense_packed()` is true with odd size-1 strides such as `[1, 2]`).
        no_grad(|| x.clone_tensor())?
    };
    let src_strides = src.strides().as_slice();
    let mut new_strides = Vec::with_capacity(out_shape.rank());
    for &s in &src_strides[..src_strides.len() - 1] {
        new_strides.push(s / 2);
    }
    let new_offset = src.storage_offset() / 2;

    let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && x.requires_grad() {
        Some(Arc::new(ViewAsComplexBackward {
            input: SavedSlot::new(x.clone()),
        }))
    } else {
        None
    };
    if zero_copy_ok {
        Ok(x.make_view_tensor_with_dtype(
            out_shape,
            Strides::new(&new_strides),
            new_offset,
            complex_dtype,
            grad_fn,
        ))
    } else {
        let raw = Tensor::from_storage_with_meta(
            src.storage().clone(),
            out_shape,
            Strides::new(&new_strides),
            new_offset,
            complex_dtype,
        );
        if let Some(node) = grad_fn {
            Ok(raw.attach_grad_fn(node))
        } else {
            Ok(raw)
        }
    }
}

/// Returns the real part of a complex tensor, or a view/clone for real inputs.
pub fn real(x: &Tensor) -> FireResult<Tensor> {
    if !x.dtype().is_complex() {
        return Ok(x.clone());
    }
    let (out_dtype, buf) = x.with_view(|vx| dispatch_complex_unary(ComplexUnaryOp::Real, vx))?;
    let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && x.requires_grad() {
        Some(Arc::new(RealPartBackward {
            input: SavedSlot::new(x.clone()),
        }))
    } else {
        None
    };
    Ok(Tensor::from_buffer_with_grad(
        buf,
        x.shape().clone(),
        out_dtype,
        grad_fn,
    ))
}

/// Returns the imaginary part of a complex tensor, or a zeros tensor for real inputs.
pub fn imag(x: &Tensor) -> FireResult<Tensor> {
    if !x.dtype().is_complex() {
        let raw = Tensor::zeros(x.dims(), x.dtype(), x.device())?;
        if is_grad_enabled() && x.requires_grad() && x.dtype().supports_autograd() {
            return Ok(raw.attach_grad_fn(Arc::new(ImagPartBackward {
                input: SavedSlot::new(x.clone()),
                input_is_complex: false,
            })));
        }
        return Ok(raw);
    }
    let (out_dtype, buf) = x.with_view(|vx| dispatch_complex_unary(ComplexUnaryOp::Imag, vx))?;
    let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && x.requires_grad() {
        Some(Arc::new(ImagPartBackward {
            input: SavedSlot::new(x.clone()),
            input_is_complex: true,
        }))
    } else {
        None
    };
    Ok(Tensor::from_buffer_with_grad(
        buf,
        x.shape().clone(),
        out_dtype,
        grad_fn,
    ))
}

/// Elementwise complex conjugate `(re, -im)` (identity for real inputs), matching `torch.conj`.
pub fn conj(x: &Tensor) -> FireResult<Tensor> {
    if !x.dtype().is_complex() {
        return Ok(x.clone());
    }
    let (out_dtype, buf) = x.with_view(|vx| dispatch_complex_unary(ComplexUnaryOp::Conj, vx))?;
    let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && x.requires_grad() {
        Some(Arc::new(ConjBackward {
            input: SavedSlot::new(x.clone()),
        }))
    } else {
        None
    };
    Ok(Tensor::from_buffer_with_grad(
        buf,
        x.shape().clone(),
        out_dtype,
        grad_fn,
    ))
}

/// Elementwise negation `-x` for complex tensors (delegates to `x.neg()` for real floats).
pub fn complex_neg(x: &Tensor) -> FireResult<Tensor> {
    if !x.dtype().is_complex() {
        return x.neg();
    }
    let (out_dtype, buf) = x.with_view(|vx| dispatch_complex_unary(ComplexUnaryOp::Neg, vx))?;
    let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && x.requires_grad() {
        Some(Arc::new(ComplexNegBackward {
            input: SavedSlot::new(x.clone()),
        }))
    } else {
        None
    };
    Ok(Tensor::from_buffer_with_grad(
        buf,
        x.shape().clone(),
        out_dtype,
        grad_fn,
    ))
}

/// Elementwise complex magnitude `hypot(re, im)` (delegates to `x.abs()` for real floats),
/// with exact Wirtinger backward `grad_x = complex(g * re / r, g * im / r)` (`0` at `r == 0`).
pub fn complex_abs(x: &Tensor) -> FireResult<Tensor> {
    if !x.dtype().is_complex() {
        return x.abs();
    }
    let (out_dtype, buf) = x.with_view(|vx| dispatch_complex_unary(ComplexUnaryOp::Abs, vx))?;
    let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && x.requires_grad() {
        Some(Arc::new(ComplexAbsBackward {
            state: SavedSlot::new((x.clone(), SavedTensor::save(x)?)),
        }))
    } else {
        None
    };
    Ok(Tensor::from_buffer_with_grad(
        buf,
        x.shape().clone(),
        out_dtype,
        grad_fn,
    ))
}

/// Elementwise phase angle `atan2(im, re)` in `[-pi, pi]`, with exact Wirtinger backward
/// `grad_x = complex(-g * im / r^2, g * re / r^2)` (`0` at `r == 0`).
pub fn angle(x: &Tensor) -> FireResult<Tensor> {
    if !x.dtype().is_complex() {
        if !x.dtype().is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "angle() requires floating-point or complex tensor, got {}",
                x.dtype()
            )));
        }
        let raw = no_grad(|| -> FireResult<Tensor> {
            let zeros = Tensor::zeros(x.dims(), x.dtype(), x.device())?;
            zeros.atan2(x)
        })?;
        if is_grad_enabled() && x.requires_grad() {
            return Ok(raw.attach_grad_fn(Arc::new(AngleBackward {
                state: SavedSlot::new((x.clone(), SavedTensor::save(x)?)),
                input_is_complex: false,
            })));
        }
        return Ok(raw);
    }
    let (out_dtype, buf) = x.with_view(|vx| dispatch_complex_unary(ComplexUnaryOp::Angle, vx))?;
    let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && x.requires_grad() {
        Some(Arc::new(AngleBackward {
            state: SavedSlot::new((x.clone(), SavedTensor::save(x)?)),
            input_is_complex: true,
        }))
    } else {
        None
    };
    Ok(Tensor::from_buffer_with_grad(
        buf,
        x.shape().clone(),
        out_dtype,
        grad_fn,
    ))
}

fn complex_binary_impl(
    a: &Tensor,
    b: &Tensor,
    op: ComplexBinaryOp,
    name: &str,
) -> FireResult<Tensor> {
    let (lhs, rhs, out_dtype) = promote_complex_pair(name, a, b)?;
    let out_shape = Shape::broadcast(lhs.shape(), rhs.shape())?;
    let buf = Tensor::with_two_views(&lhs, &rhs, |va, vb| {
        dispatch_complex_binary(op, va, vb, &out_shape)
    })?;
    let grad_fn: Option<Arc<dyn GradNode>> =
        if is_grad_enabled() && (lhs.requires_grad() || rhs.requires_grad()) {
            match op {
                ComplexBinaryOp::Add => Some(Arc::new(ComplexAddSubBackward {
                    state: SavedSlot::new((lhs.clone(), rhs.clone())),
                    is_sub: false,
                })),
                ComplexBinaryOp::Sub => Some(Arc::new(ComplexAddSubBackward {
                    state: SavedSlot::new((lhs.clone(), rhs.clone())),
                    is_sub: true,
                })),
                ComplexBinaryOp::Mul => Some(Arc::new(ComplexMulBackward {
                    state: SavedSlot::new((
                        lhs.clone(),
                        rhs.clone(),
                        rhs.requires_grad()
                            .then(|| SavedTensor::save(&lhs))
                            .transpose()?,
                        lhs.requires_grad()
                            .then(|| SavedTensor::save(&rhs))
                            .transpose()?,
                    )),
                })),
                ComplexBinaryOp::Div => Some(Arc::new(ComplexDivBackward {
                    state: SavedSlot::new((
                        lhs.clone(),
                        rhs.clone(),
                        rhs.requires_grad()
                            .then(|| SavedTensor::save(&lhs))
                            .transpose()?,
                        (lhs.requires_grad() || rhs.requires_grad())
                            .then(|| SavedTensor::save(&rhs))
                            .transpose()?,
                    )),
                })),
            }
        } else {
            None
        };
    Ok(Tensor::from_buffer_with_grad(
        buf, out_shape, out_dtype, grad_fn,
    ))
}

/// Broadcasted complex addition `a + b` with exact Wirtinger autograd.
pub fn complex_add(a: &Tensor, b: &Tensor) -> FireResult<Tensor> {
    complex_binary_impl(a, b, ComplexBinaryOp::Add, "complex_add")
}

/// Broadcasted complex subtraction `a - b` with exact Wirtinger autograd.
pub fn complex_sub(a: &Tensor, b: &Tensor) -> FireResult<Tensor> {
    complex_binary_impl(a, b, ComplexBinaryOp::Sub, "complex_sub")
}

/// Broadcasted complex multiplication `a * b` with exact Wirtinger autograd
/// (`grad_a = grad_out * conj(b)`, `grad_b = grad_out * conj(a)`).
pub fn complex_mul(a: &Tensor, b: &Tensor) -> FireResult<Tensor> {
    complex_binary_impl(a, b, ComplexBinaryOp::Mul, "complex_mul")
}

/// Broadcasted complex division `a / b` with exact Wirtinger autograd
/// (`grad_a = grad_out / conj(b)`, `grad_b = -grad_out * conj(a / (b * b))`).
pub fn complex_div(a: &Tensor, b: &Tensor) -> FireResult<Tensor> {
    complex_binary_impl(a, b, ComplexBinaryOp::Div, "complex_div")
}

// Inherent convenience methods on `Tensor`.
impl Tensor {
    /// Constructs a contiguous `Complex64` tensor from `(re, im)` `f32` pairs on `device`.
    pub fn from_c64(data: &[(f32, f32)], shape: &[usize], device: Device) -> FireResult<Self> {
        let shape_obj = Shape::try_new(shape)?;
        let numel = shape_obj.checked_numel()?;
        if data.len() != numel {
            return Err(FireError::ShapeMismatch(format!(
                "from_c64: expected {numel} elements for shape {shape_obj}, got {}",
                data.len()
            )));
        }
        let byte_len = checked_byte_len(numel, DType::Complex64)?;
        let buf = if device == Device::Meta {
            StorageBuffer::alloc_zeroed(Device::Meta, byte_len)?
        } else {
            let mut bytes = Vec::with_capacity(byte_len);
            for &(re, im) in data {
                bytes.extend_from_slice(&re.to_le_bytes());
                bytes.extend_from_slice(&im.to_le_bytes());
            }
            StorageBuffer::from_bytes(device, &bytes)?
        };
        Ok(Self::from_storage_buffer(buf, shape_obj, DType::Complex64))
    }

    /// Constructs a contiguous `Complex128` tensor from `(re, im)` `f64` pairs on `device`.
    pub fn from_c128(data: &[(f64, f64)], shape: &[usize], device: Device) -> FireResult<Self> {
        let shape_obj = Shape::try_new(shape)?;
        let numel = shape_obj.checked_numel()?;
        if data.len() != numel {
            return Err(FireError::ShapeMismatch(format!(
                "from_c128: expected {numel} elements for shape {shape_obj}, got {}",
                data.len()
            )));
        }
        let byte_len = checked_byte_len(numel, DType::Complex128)?;
        let buf = if device == Device::Meta {
            StorageBuffer::alloc_zeroed(Device::Meta, byte_len)?
        } else {
            let mut bytes = Vec::with_capacity(byte_len);
            for &(re, im) in data {
                bytes.extend_from_slice(&re.to_le_bytes());
                bytes.extend_from_slice(&im.to_le_bytes());
            }
            StorageBuffer::from_bytes(device, &bytes)?
        };
        Ok(Self::from_storage_buffer(buf, shape_obj, DType::Complex128))
    }

    /// Returns the real part of this tensor.
    pub fn real(&self) -> FireResult<Self> {
        real(self)
    }

    /// Returns the imaginary part of this tensor.
    pub fn imag(&self) -> FireResult<Self> {
        imag(self)
    }

    /// Returns the elementwise complex conjugate of this tensor.
    pub fn conj(&self) -> FireResult<Self> {
        conj(self)
    }

    /// Returns the elementwise phase angle `atan2(im, re)` of this tensor.
    pub fn angle(&self) -> FireResult<Self> {
        angle(self)
    }

    /// Returns the elementwise magnitude `hypot(re, im)` (or `|x|` for real inputs).
    pub fn complex_abs(&self) -> FireResult<Self> {
        complex_abs(self)
    }

    /// Zero-copy view of a complex tensor `[...]` as real `[..., 2]`.
    pub fn view_as_real(&self) -> FireResult<Self> {
        view_as_real(self)
    }

    /// Views a real tensor `[..., 2]` as complex `[...]`.
    pub fn view_as_complex(&self) -> FireResult<Self> {
        view_as_complex(self)
    }

    /// Copies logical complex elements (`Complex64` or `Complex128`) to a host `Vec<(f32, f32)>`.
    pub fn to_c64_vec(&self) -> FireResult<Vec<(f32, f32)>> {
        match self.dtype() {
            DType::Complex64 => {
                let bytes = self.to_bytes()?;
                let (chunks, _) = bytes.as_chunks::<8>();
                Ok(chunks
                    .iter()
                    .map(|c| {
                        (
                            f32::from_le_bytes([c[0], c[1], c[2], c[3]]),
                            f32::from_le_bytes([c[4], c[5], c[6], c[7]]),
                        )
                    })
                    .collect())
            }
            DType::Complex128 => Ok(self
                .to_c128_vec()?
                .into_iter()
                .map(|(r, i)| (r as f32, i as f32))
                .collect()),
            other => Err(FireError::DTypeMismatch(format!(
                "to_c64_vec() requires Complex64 or Complex128 dtype, got {other}"
            ))),
        }
    }

    /// Copies logical complex elements (`Complex128` or `Complex64`) to a host `Vec<(f64, f64)>`.
    pub fn to_c128_vec(&self) -> FireResult<Vec<(f64, f64)>> {
        match self.dtype() {
            DType::Complex128 => {
                let bytes = self.to_bytes()?;
                let (chunks, _) = bytes.as_chunks::<16>();
                Ok(chunks
                    .iter()
                    .map(|c| {
                        (
                            f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]),
                            f64::from_le_bytes([
                                c[8], c[9], c[10], c[11], c[12], c[13], c[14], c[15],
                            ]),
                        )
                    })
                    .collect())
            }
            DType::Complex64 => Ok(self
                .to_c64_vec()?
                .into_iter()
                .map(|(r, i)| (f64::from(r), f64::from(i)))
                .collect()),
            other => Err(FireError::DTypeMismatch(format!(
                "to_c128_vec() requires Complex64 or Complex128 dtype, got {other}"
            ))),
        }
    }
}
