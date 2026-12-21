//! Fused ternary arithmetic (`addcmul`, `addcdiv`), BLAS multiply-add (`addmv`, `addbmm`),
//! and vector cross product (`cross`).

use std::sync::Arc;

use fire_types::{DType, FireError, FireResult, Shape};

use crate::autograd::{
    is_grad_enabled, no_grad, reduce_grad_to_shape, GradNode, SavedSlot, SavedTensor,
};
use crate::ops::amp::autocast_low_precision;
use crate::ops::linalg_complex::reduce_complex_grad_to_shape;
use crate::ops::{
    scalar_const_f64_like, validate_float_dtype, validate_same_device, validate_same_dtype,
};
use crate::tensor::Tensor;

/// Scales a real floating-point or complex tensor by a real `f64` factor while preserving
/// full `F64` precision and autograd.
#[inline]
fn scale_tensor_f64(t: &Tensor, factor: f64) -> FireResult<Tensor> {
    if factor == 1.0 {
        return Ok(t.clone());
    }
    let c = scalar_const_f64_like(factor, t)?;
    t.mul(&c)
}

/// Reduces a broadcasted real or complex gradient tensor back to `target_shape`,
/// preserving higher-order autograd (`create_graph = true`) and zero OpenCL iGPU fallback.
#[inline]
fn unbroadcast_grad(grad: &Tensor, target_shape: &Shape) -> FireResult<Tensor> {
    if grad.shape() == target_shape {
        return Ok(grad.clone());
    }
    if grad.dtype().is_complex() {
        reduce_complex_grad_to_shape(grad, target_shape)
    } else {
        reduce_grad_to_shape(grad, target_shape)
    }
}

/// Validates that `t` has a floating-point or complex dtype.
#[inline]
pub(super) fn validate_float_or_complex(op: &str, t: &Tensor) -> FireResult<()> {
    if t.dtype().is_floating_point() || t.dtype().is_complex() {
        Ok(())
    } else {
        Err(FireError::DTypeMismatch(format!(
            "{op}(): expected floating-point or complex dtype, got {}",
            t.dtype()
        )))
    }
}

/// Preserves `bias` in the autograd graph when `beta == 0.0` in [`addmv`] / [`addbmm`] without
/// evaluating `0.0 * bias` (preventing `0.0 * NaN = NaN` in both forward and backward).
struct ZeroBiasKeepRhsBackward {
    state: SavedSlot<(Tensor, Tensor)>,
}

impl GradNode for ZeroBiasKeepRhsBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(bias, rhs)| vec![bias.clone(), rhs.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (bias, rhs) = self.state.get()?;
        let g_bias = if bias.requires_grad() {
            Some(Tensor::zeros_like(&bias)?)
        } else {
            None
        };
        let g_rhs = if rhs.requires_grad() {
            Some(grad_output.clone())
        } else {
            None
        };
        Ok(vec![g_bias, g_rhs])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

/// Zero-gradient node for empty-batch (`B == 0`) `addbmm` contractions.
pub(super) struct ZeroInputsBackward {
    pub(super) inputs: SavedSlot<Vec<Tensor>>,
}

impl GradNode for ZeroInputsBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.inputs.with_ref(Clone::clone).unwrap_or_default()
    }

    fn backward(&self, _grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let inputs = self.inputs.get()?;
        let mut grads = Vec::with_capacity(inputs.len());
        for inp in &inputs {
            if inp.requires_grad() {
                grads.push(Some(Tensor::zeros_like(inp)?));
            } else {
                grads.push(None);
            }
        }
        Ok(grads)
    }

    fn release_variables(&self) {
        self.inputs.release();
    }
}

/// Differentiable backward for `y = input + value * (tensor1 * tensor2)` supporting broadcast
/// un-reduction, complex Wirtinger conjugation, and higher-order `create_graph = true`.
struct AddcmulBackward {
    state: SavedSlot<(Tensor, Tensor, Tensor, SavedTensor, SavedTensor)>,
    value: f64,
}

impl GradNode for AddcmulBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(inp, t1, t2, _, _)| vec![inp.clone(), t1.clone(), t2.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (inp, t1, t2, saved_t1, saved_t2) = self.state.get()?;
        let is_complex = grad_output.dtype().is_complex();

        let g_inp = if inp.requires_grad() {
            Some(unbroadcast_grad(grad_output, inp.shape())?)
        } else {
            None
        };

        let need_t1 = t1.requires_grad();
        let need_t2 = t2.requires_grad();
        if !need_t1 && !need_t2 {
            return Ok(vec![g_inp, None, None]);
        }

        let g_scaled = scale_tensor_f64(grad_output, self.value)?;

        let g_t1 = if need_t1 {
            let t2_val = saved_t2.check_and_get()?;
            let t2_eff = if is_complex {
                t2_val.conj()?
            } else {
                t2_val.clone()
            };
            let raw = g_scaled.mul(&t2_eff)?;
            Some(unbroadcast_grad(&raw, t1.shape())?)
        } else {
            None
        };

        let g_t2 = if need_t2 {
            let t1_val = saved_t1.check_and_get()?;
            let t1_eff = if is_complex {
                t1_val.conj()?
            } else {
                t1_val.clone()
            };
            let raw = g_scaled.mul(&t1_eff)?;
            Some(unbroadcast_grad(&raw, t2.shape())?)
        } else {
            None
        };

        Ok(vec![g_inp, g_t1, g_t2])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

/// Differentiable backward for `y = input + value * (tensor1 / tensor2)` supporting broadcast
/// un-reduction, complex Wirtinger conjugation, and higher-order `create_graph = true`.
struct AddcdivBackward {
    state: SavedSlot<(Tensor, Tensor, Tensor, SavedTensor, SavedTensor)>,
    value: f64,
}

impl GradNode for AddcdivBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(inp, t1, t2, _, _)| vec![inp.clone(), t1.clone(), t2.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (inp, t1, t2, saved_t1, saved_t2) = self.state.get()?;
        let is_complex = grad_output.dtype().is_complex();

        let g_inp = if inp.requires_grad() {
            Some(unbroadcast_grad(grad_output, inp.shape())?)
        } else {
            None
        };

        let need_t1 = t1.requires_grad();
        let need_t2 = t2.requires_grad();
        if !need_t1 && !need_t2 {
            return Ok(vec![g_inp, None, None]);
        }

        let g_scaled = scale_tensor_f64(grad_output, self.value)?;
        let t2_val = saved_t2.check_and_get()?;
        let t2_eff = if is_complex {
            t2_val.conj()?
        } else {
            t2_val.clone()
        };

        let g_t1 = if need_t1 {
            let raw = g_scaled.div(&t2_eff)?;
            Some(unbroadcast_grad(&raw, t1.shape())?)
        } else {
            None
        };

        let g_t2 = if need_t2 {
            let t1_val = saved_t1.check_and_get()?;
            let t1_eff = if is_complex {
                t1_val.conj()?
            } else {
                t1_val.clone()
            };
            let denom = t2_eff.mul(&t2_eff)?;
            let raw = g_scaled.mul(&t1_eff)?.neg()?.div(&denom)?;
            Some(unbroadcast_grad(&raw, t2.shape())?)
        } else {
            None
        };

        Ok(vec![g_inp, g_t1, g_t2])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

/// Differentiable backward for `cross(a, b, dim)` supporting real and complex Wirtinger
/// gradients (`grad_a = b.conj() x grad_out`, `grad_b = grad_out x a.conj()`), broadcasting,
/// and higher-order `create_graph = true`.
struct CrossBackward {
    state: SavedSlot<(Tensor, Tensor, SavedTensor, SavedTensor)>,
    dim: usize,
}

impl GradNode for CrossBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(a, b, _, _)| vec![a.clone(), b.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (a, b, saved_a, saved_b) = self.state.get()?;
        let is_complex = grad_output.dtype().is_complex();
        let d_opt = Some(self.dim as isize);

        let g_a = if a.requires_grad() {
            let b_val = saved_b.check_and_get()?;
            let b_eff = if is_complex {
                b_val.conj()?
            } else {
                b_val.clone()
            };
            let raw = cross(&b_eff, grad_output, d_opt)?;
            Some(unbroadcast_grad(&raw, a.shape())?)
        } else {
            None
        };

        let g_b = if b.requires_grad() {
            let a_val = saved_a.check_and_get()?;
            let a_eff = if is_complex {
                a_val.conj()?
            } else {
                a_val.clone()
            };
            let raw = cross(grad_output, &a_eff, d_opt)?;
            Some(unbroadcast_grad(&raw, b.shape())?)
        } else {
            None
        };

        Ok(vec![g_a, g_b])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

/// Computes broadcasted `input + value * (tensor1 * tensor2)` via native backend dispatch
/// (`cpu_fallback_ops == 0` on OpenCL iGPU), matching `torch.addcmul`.
///
/// Supports full reverse-mode and higher-order (`create_graph = true`) autograd with broadcast
/// un-reduction and complex Wirtinger conjugation.
pub fn addcmul(
    input: &Tensor,
    tensor1: &Tensor,
    tensor2: &Tensor,
    value: f64,
) -> FireResult<Tensor> {
    validate_same_device("addcmul", input, tensor1)?;
    validate_same_device("addcmul", input, tensor2)?;
    validate_same_dtype("addcmul", input, tensor1)?;
    validate_same_dtype("addcmul", input, tensor2)?;
    let dtype = input.dtype();
    if dtype == DType::Bool {
        return Err(FireError::DTypeMismatch(
            "addcmul(): Bool dtype is not supported".into(),
        ));
    }

    let s12 = Shape::broadcast(tensor1.shape(), tensor2.shape())?;
    let out_shape = Shape::broadcast(input.shape(), &s12)?;

    let inp_exp = no_grad(|| input.expand(out_shape.dims()))?;
    let t1_exp = no_grad(|| tensor1.expand(out_shape.dims()))?;
    let t2_exp = no_grad(|| tensor2.expand(out_shape.dims()))?;

    let out_buf = Tensor::with_three_views(&inp_exp, &t1_exp, &t2_exp, |vi, v1, v2| {
        fire_backend::run_addcmul(vi, v1, v2, value)
    })?;

    let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled()
        && dtype.supports_autograd()
        && (input.requires_grad() || tensor1.requires_grad() || tensor2.requires_grad())
    {
        Some(Arc::new(AddcmulBackward {
            state: SavedSlot::new((
                input.clone(),
                tensor1.clone(),
                tensor2.clone(),
                SavedTensor::save(tensor1)?,
                SavedTensor::save(tensor2)?,
            )),
            value,
        }))
    } else {
        None
    };

    Ok(Tensor::from_buffer_with_grad(
        out_buf, out_shape, dtype, grad_fn,
    ))
}

/// Computes broadcasted `input + value * (tensor1 / tensor2)` via native backend dispatch
/// (`cpu_fallback_ops == 0` on OpenCL iGPU), matching `torch.addcdiv`.
///
/// Supports full reverse-mode and higher-order (`create_graph = true`) autograd with broadcast
/// un-reduction and complex Wirtinger conjugation.
pub fn addcdiv(
    input: &Tensor,
    tensor1: &Tensor,
    tensor2: &Tensor,
    value: f64,
) -> FireResult<Tensor> {
    validate_same_device("addcdiv", input, tensor1)?;
    validate_same_device("addcdiv", input, tensor2)?;
    validate_same_dtype("addcdiv", input, tensor1)?;
    validate_same_dtype("addcdiv", input, tensor2)?;
    validate_float_or_complex("addcdiv", input)?;
    let dtype = input.dtype();

    let s12 = Shape::broadcast(tensor1.shape(), tensor2.shape())?;
    let out_shape = Shape::broadcast(input.shape(), &s12)?;

    let inp_exp = no_grad(|| input.expand(out_shape.dims()))?;
    let t1_exp = no_grad(|| tensor1.expand(out_shape.dims()))?;
    let t2_exp = no_grad(|| tensor2.expand(out_shape.dims()))?;

    let out_buf = Tensor::with_three_views(&inp_exp, &t1_exp, &t2_exp, |vi, v1, v2| {
        fire_backend::run_addcdiv(vi, v1, v2, value)
    })?;

    let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled()
        && dtype.supports_autograd()
        && (input.requires_grad() || tensor1.requires_grad() || tensor2.requires_grad())
    {
        Some(Arc::new(AddcdivBackward {
            state: SavedSlot::new((
                input.clone(),
                tensor1.clone(),
                tensor2.clone(),
                SavedTensor::save(tensor1)?,
                SavedTensor::save(tensor2)?,
            )),
            value,
        }))
    } else {
        None
    };

    Ok(Tensor::from_buffer_with_grad(
        out_buf, out_shape, dtype, grad_fn,
    ))
}

/// Computes `beta * input + alpha * (mat @ vec)` for 2-D `mat [M, K]`, 1-D `vec [K]`, and
/// `input` broadcastable to `[M]`, matching `torch.addmv`.
///
/// When `beta == 0.0`, `input` is not multiplied by `0.0` (so `NaN`s in `input` do not pollute
/// the output) while preserving a zero gradient for `input` if `input.requires_grad()`.
pub fn addmv(
    input: &Tensor,
    mat: &Tensor,
    vec: &Tensor,
    beta: f64,
    alpha: f64,
) -> FireResult<Tensor> {
    validate_same_device("addmv", input, mat)?;
    validate_same_device("addmv", mat, vec)?;

    let is_complex =
        input.dtype().is_complex() || mat.dtype().is_complex() || vec.dtype().is_complex();
    let (bias, m, v) = if is_complex {
        validate_same_dtype("addmv", input, mat)?;
        validate_same_dtype("addmv", mat, vec)?;
        (input.clone(), mat.clone(), vec.clone())
    } else {
        let bias = autocast_low_precision(input)?;
        let m = autocast_low_precision(mat)?;
        let v = autocast_low_precision(vec)?;
        validate_same_dtype("addmv", &bias, &m)?;
        validate_same_dtype("addmv", &m, &v)?;
        validate_float_dtype("addmv", &bias)?;
        (bias, m, v)
    };

    if m.rank() != 2 || v.rank() != 1 {
        return Err(FireError::ShapeMismatch(format!(
            "addmv(): expected 2D mat [M, K] and 1D vec [K], got {} and {}",
            m.shape(),
            v.shape()
        )));
    }
    if m.dims()[1] != v.dims()[0] {
        return Err(FireError::ShapeMismatch(format!(
            "addmv(): size mismatch between mat {} and vec {}",
            m.shape(),
            v.shape()
        )));
    }
    let out_shape = Shape::try_new(&[m.dims()[0]])?;
    let bcast = Shape::broadcast(bias.shape(), &out_shape)?;
    if bcast != out_shape {
        return Err(FireError::ShapeMismatch(format!(
            "addmv(): input shape {} cannot broadcast to output shape {out_shape}",
            bias.shape()
        )));
    }

    let mv = m.matmul(&v.unsqueeze(1)?)?.squeeze_dim(1)?;
    let rhs = scale_tensor_f64(&mv, alpha)?;
    if beta == 0.0 {
        if is_grad_enabled() && bias.requires_grad() {
            let node = ZeroBiasKeepRhsBackward {
                state: SavedSlot::new((bias, rhs.clone())),
            };
            return Ok(rhs.attach_grad_fn(Arc::new(node)));
        }
        return Ok(rhs);
    }
    let lhs = scale_tensor_f64(&bias, beta)?;
    lhs.add(&rhs)
}

/// Computes `beta * input + alpha * sum_b (batch1[b] @ batch2[b])` for 3-D `batch1 [B, M, K]`,
/// 3-D `batch2 [B, K, N]`, and `input` broadcastable to `[M, N]`, matching `torch.addbmm`.
///
/// When `beta == 0.0`, `input` is not multiplied by `0.0` (so `NaN`s in `input` do not pollute
/// the output) while preserving a zero gradient for `input` if `input.requires_grad()`.
pub fn addbmm(
    input: &Tensor,
    batch1: &Tensor,
    batch2: &Tensor,
    beta: f64,
    alpha: f64,
) -> FireResult<Tensor> {
    validate_same_device("addbmm", input, batch1)?;
    validate_same_device("addbmm", batch1, batch2)?;

    let is_complex =
        input.dtype().is_complex() || batch1.dtype().is_complex() || batch2.dtype().is_complex();
    let (bias, b1, b2) = if is_complex {
        validate_same_dtype("addbmm", input, batch1)?;
        validate_same_dtype("addbmm", batch1, batch2)?;
        (input.clone(), batch1.clone(), batch2.clone())
    } else {
        let bias = autocast_low_precision(input)?;
        let b1 = autocast_low_precision(batch1)?;
        let b2 = autocast_low_precision(batch2)?;
        validate_same_dtype("addbmm", &bias, &b1)?;
        validate_same_dtype("addbmm", &b1, &b2)?;
        validate_float_dtype("addbmm", &bias)?;
        (bias, b1, b2)
    };

    if b1.rank() != 3 || b2.rank() != 3 {
        return Err(FireError::ShapeMismatch(format!(
            "addbmm(): expected 3D batch1 [B, M, K] and batch2 [B, K, N], got {} and {}",
            b1.shape(),
            b2.shape()
        )));
    }
    if b1.dims()[0] != b2.dims()[0] {
        return Err(FireError::ShapeMismatch(format!(
            "addbmm(): batch size mismatch ({} vs {})",
            b1.shape(),
            b2.shape()
        )));
    }
    if b1.dims()[2] != b2.dims()[1] {
        return Err(FireError::ShapeMismatch(format!(
            "addbmm(): inner dimension mismatch ({} vs {})",
            b1.shape(),
            b2.shape()
        )));
    }

    let m = b1.dims()[1];
    let n = b2.dims()[2];
    let out_shape = Shape::try_new(&[m, n])?;
    let bcast = Shape::broadcast(bias.shape(), &out_shape)?;
    if bcast != out_shape {
        return Err(FireError::ShapeMismatch(format!(
            "addbmm(): input shape {} cannot broadcast to output shape {out_shape}",
            bias.shape()
        )));
    }

    let bmm_sum = if b1.dims()[0] == 0 {
        let raw = Tensor::zeros(&[m, n], b1.dtype(), b1.device())?;
        if is_grad_enabled() && (b1.requires_grad() || b2.requires_grad()) {
            let mut deps = Vec::new();
            if b1.requires_grad() {
                deps.push(b1);
            }
            if b2.requires_grad() {
                deps.push(b2);
            }
            raw.attach_grad_fn(Arc::new(ZeroInputsBackward {
                inputs: SavedSlot::new(deps),
            }))
        } else {
            raw
        }
    } else {
        let prod = b1.matmul(&b2)?;
        if is_complex {
            prod.view_as_real()?.sum_dim(0, false)?.view_as_complex()?
        } else {
            prod.sum_dims(&[0], false)?
        }
    };

    let rhs = scale_tensor_f64(&bmm_sum, alpha)?;
    if beta == 0.0 {
        if is_grad_enabled() && bias.requires_grad() {
            let node = ZeroBiasKeepRhsBackward {
                state: SavedSlot::new((bias, rhs.clone())),
            };
            return Ok(rhs.attach_grad_fn(Arc::new(node)));
        }
        return Ok(rhs);
    }
    let lhs = scale_tensor_f64(&bias, beta)?;
    lhs.add(&rhs)
}

/// Computes the 3-element vector cross product `a x b` along optional `dim` via native backend
/// dispatch (`fire_backend::run_cross`, `cpu_fallback_ops == 0` on OpenCL iGPU), supporting
/// floating-point, integer, and complex (`Complex64`/`Complex128`) dtypes with exact Wirtinger
/// and higher-order (`create_graph = true`) autograd, matching `torch.cross` / `torch.linalg.cross`.
///
/// If `dim` is `None`, selects the first dimension of size 3.
pub fn cross(a: &Tensor, b: &Tensor, dim: Option<isize>) -> FireResult<Tensor> {
    validate_same_device("cross", a, b)?;
    validate_same_dtype("cross", a, b)?;
    let dtype = a.dtype();
    if dtype == DType::Bool {
        return Err(FireError::DTypeMismatch(
            "cross(): Bool dtype is not supported".into(),
        ));
    }

    if a.rank() != b.rank() {
        return Err(FireError::ShapeMismatch(format!(
            "cross(): inputs must have the same number of dimensions, got {} and {}",
            a.shape(),
            b.shape()
        )));
    }
    let rank = a.rank();
    let d = match dim {
        Some(raw_d) => {
            if rank == 0 {
                return Err(FireError::ShapeMismatch(
                    "cross(): inputs must have at least 1 dimension of size 3".into(),
                ));
            }
            let resolved = a.shape().resolve_dim(raw_d)?;
            if a.dims()[resolved] != 3 || b.dims()[resolved] != 3 {
                return Err(FireError::ShapeMismatch(format!(
                    "cross(): dimension {raw_d} (resolved {resolved}) must have size 3 in both inputs, got {} and {}",
                    a.shape(),
                    b.shape()
                )));
            }
            resolved
        }
        None => (0..rank)
            .find(|&i| a.dims()[i] == 3 && b.dims()[i] == 3)
            .ok_or_else(|| {
                FireError::InvalidArgument(format!(
                    "cross(): no dimension of size 3 found in both inputs {} and {}",
                    a.shape(),
                    b.shape()
                ))
            })?,
    };
    let out_shape = Shape::broadcast(a.shape(), b.shape())?;

    let a_exp = no_grad(|| a.expand(out_shape.dims()))?;
    let b_exp = no_grad(|| b.expand(out_shape.dims()))?;

    let out_buf =
        Tensor::with_two_views(&a_exp, &b_exp, |va, vb| fire_backend::run_cross(va, vb, d))?;

    let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled()
        && dtype.supports_autograd()
        && (a.requires_grad() || b.requires_grad())
    {
        Some(Arc::new(CrossBackward {
            state: SavedSlot::new((
                a.clone(),
                b.clone(),
                SavedTensor::save(a)?,
                SavedTensor::save(b)?,
            )),
            dim: d,
        }))
    } else {
        None
    };

    Ok(Tensor::from_buffer_with_grad(
        out_buf, out_shape, dtype, grad_fn,
    ))
}

impl Tensor {
    /// Elementwise fused multiply-add `self + value * (tensor1 * tensor2)` (see [`addcmul`]).
    pub fn addcmul(&self, tensor1: &Tensor, tensor2: &Tensor, value: f64) -> FireResult<Self> {
        addcmul(self, tensor1, tensor2, value)
    }

    /// Elementwise fused divide-add `self + value * (tensor1 / tensor2)` (see [`addcdiv`]).
    pub fn addcdiv(&self, tensor1: &Tensor, tensor2: &Tensor, value: f64) -> FireResult<Self> {
        addcdiv(self, tensor1, tensor2, value)
    }

    /// Matrix-vector multiply-add `beta * self + alpha * (mat @ vec)` (see [`addmv`]).
    pub fn addmv(&self, mat: &Tensor, vec: &Tensor, beta: f64, alpha: f64) -> FireResult<Self> {
        addmv(self, mat, vec, beta, alpha)
    }

    /// Summed batched matrix multiply-add `beta * self + alpha * sum_b(b1[b] @ b2[b])` (see [`addbmm`]).
    pub fn addbmm(
        &self,
        batch1: &Tensor,
        batch2: &Tensor,
        beta: f64,
        alpha: f64,
    ) -> FireResult<Self> {
        addbmm(self, batch1, batch2, beta, alpha)
    }

    /// Vector cross product `self x other` along optional `dim` supporting float, integer, and
    /// complex dtypes with Wirtinger autograd (see [`cross`]).
    ///
    /// Named `linalg_cross` on `Tensor` to preserve backward compatibility with the existing
    /// Wave 9 `Tensor::cross(&self, other: &Tensor, dim: isize)` signature in `ops::linalg_full`.
    pub fn linalg_cross(&self, other: &Tensor, dim: Option<isize>) -> FireResult<Self> {
        cross(self, other, dim)
    }
}
