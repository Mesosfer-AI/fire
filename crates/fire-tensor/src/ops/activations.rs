//! Differentiable extended activation functions (`leaky_relu`, `elu`, `selu`, `celu`, `mish`,
//! `hardswish`, `hardsigmoid`, `hardtanh`, `softplus`, `softsign`, `logsigmoid`, `prelu`, `glu`)
//! and non-constant 1D/2D/3D padding modes (`PadMode::{Constant, Reflect, Replicate, Circular}`).

use std::sync::Arc;

use fire_backend::ExtActivationOp;
use fire_types::{FireError, FireResult, Shape};

use crate::autograd::{is_grad_enabled, reduce_grad_to_shape, GradNode, SavedSlot, SavedTensor};
use crate::ops::{
    scalar_const_f64_like, validate_float_dtype, validate_same_device, validate_same_dtype,
};
use crate::tensor::Tensor;

pub use fire_backend::{PadMode, SELU_ALPHA, SELU_SCALE};

// ============================================================================
// Backward Nodes (`SavedSlot` + `release_variables()`, `create_graph`-ready)
// ============================================================================

struct PadModeBackward {
    input: SavedSlot<Tensor>,
    in_shape: Shape,
    pad: Vec<isize>,
    mode: PadMode,
}

impl GradNode for PadModeBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let gx = pad_mode_backward_tensor(grad_output, &self.in_shape, &self.pad, self.mode)?;
        Ok(vec![Some(gx)])
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

/// Adjoint backward node for `PadModeBackward` so `create_graph = true` differentiates through
/// reflected/replicated/circular gradient accumulation to arbitrary order.
struct PadModeAdjointBackward {
    grad_out_in: SavedSlot<Tensor>,
    pad: Vec<isize>,
    mode: PadMode,
}

impl GradNode for PadModeAdjointBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.grad_out_in
            .with_ref(|t| vec![t.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_of_grad_in: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let gg = pad_with_mode(grad_of_grad_in, &self.pad, self.mode, 0.0)?;
        Ok(vec![Some(gg)])
    }

    fn release_variables(&self) {
        self.grad_out_in.release();
    }
}

fn pad_mode_backward_tensor(
    grad_output: &Tensor,
    in_shape: &Shape,
    pad: &[isize],
    mode: PadMode,
) -> FireResult<Tensor> {
    let buf =
        grad_output.with_view(|vg| fire_backend::run_pad_mode_backward(vg, in_shape, pad, mode))?;
    let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && grad_output.requires_grad() {
        Some(Arc::new(PadModeAdjointBackward {
            grad_out_in: SavedSlot::new(grad_output.clone()),
            pad: pad.to_vec(),
            mode,
        }))
    } else {
        None
    };
    Ok(Tensor::from_buffer_with_grad(
        buf,
        in_shape.clone(),
        grad_output.dtype(),
        grad_fn,
    ))
}

struct ExtActivationBackward {
    op: ExtActivationOp,
    p0: f64,
    p1: f64,
    state: SavedSlot<(Tensor, SavedTensor)>,
}

impl GradNode for ExtActivationBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(x, _)| vec![x.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (x_orig, saved_x) = self.state.get()?;
        if !x_orig.requires_grad() {
            return Ok(vec![None]);
        }
        let x = saved_x.check_and_get()?;

        if is_grad_enabled() {
            let gx = match self.op {
                ExtActivationOp::LeakyRelu => {
                    let slope = scalar_const_f64_like(self.p0, x)?;
                    Tensor::where_cond(&x.gt_scalar(0.0)?, grad_output, &grad_output.mul(&slope)?)?
                }
                ExtActivationOp::Elu => {
                    let pos = x.gt_scalar(0.0)?;
                    let zero = Tensor::zeros_like(x)?;
                    let x_neg = Tensor::where_cond(&pos, &zero, x)?;
                    let alpha = scalar_const_f64_like(self.p0, x)?;
                    let neg = grad_output.mul(&alpha)?.mul(&x_neg.exp()?)?;
                    Tensor::where_cond(&pos, grad_output, &neg)?
                }
                ExtActivationOp::Selu => {
                    let pos = x.gt_scalar(0.0)?;
                    let zero = Tensor::zeros_like(x)?;
                    let x_neg = Tensor::where_cond(&pos, &zero, x)?;
                    let scale = scalar_const_f64_like(SELU_SCALE, x)?;
                    let alpha_scale = scalar_const_f64_like(SELU_SCALE * SELU_ALPHA, x)?;
                    let pos_g = grad_output.mul(&scale)?;
                    let neg = grad_output.mul(&alpha_scale)?.mul(&x_neg.exp()?)?;
                    Tensor::where_cond(&pos, &pos_g, &neg)?
                }
                ExtActivationOp::Celu => {
                    let pos = x.gt_scalar(0.0)?;
                    let zero = Tensor::zeros_like(x)?;
                    let x_neg = Tensor::where_cond(&pos, &zero, x)?;
                    let inv_alpha = scalar_const_f64_like(1.0 / self.p0, x)?;
                    let neg = grad_output.mul(&x_neg.mul(&inv_alpha)?.exp()?)?;
                    Tensor::where_cond(&pos, grad_output, &neg)?
                }
                ExtActivationOp::Mish => {
                    let tsp = softplus(x, 1.0, 20.0)?.tanh()?;
                    let sig = x.sigmoid()?;
                    let one = scalar_const_f64_like(1.0, x)?;
                    let deriv = tsp.add(&x.mul(&sig)?.mul(&one.sub(&tsp.square()?)?)?)?;
                    grad_output.mul(&deriv)?
                }
                ExtActivationOp::Hardswish => {
                    let zero = Tensor::zeros_like(grad_output)?;
                    let inv3 = scalar_const_f64_like(1.0 / 3.0, x)?;
                    let half = scalar_const_f64_like(0.5, x)?;
                    let mid = grad_output.mul(&x.mul(&inv3)?.add(&half)?)?;
                    let ge3 = Tensor::where_cond(&x.ge_scalar(3.0)?, grad_output, &mid)?;
                    Tensor::where_cond(&x.le_scalar(-3.0)?, &zero, &ge3)?
                }
                ExtActivationOp::Hardsigmoid => {
                    let zero = Tensor::zeros_like(grad_output)?;
                    let inv6 = scalar_const_f64_like(1.0 / 6.0, x)?;
                    let in_range = x.gt_scalar(-3.0)?.logical_and(&x.lt_scalar(3.0)?)?;
                    Tensor::where_cond(&in_range, &grad_output.mul(&inv6)?, &zero)?
                }
                ExtActivationOp::Hardtanh => {
                    let zero = Tensor::zeros_like(grad_output)?;
                    let in_range = x.gt_scalar(self.p0)?.logical_and(&x.lt_scalar(self.p1)?)?;
                    Tensor::where_cond(&in_range, grad_output, &zero)?
                }
                ExtActivationOp::Softplus => {
                    let beta = scalar_const_f64_like(self.p0, x)?;
                    let xb = x.mul(&beta)?;
                    let sig = xb.sigmoid()?;
                    Tensor::where_cond(
                        &xb.gt_scalar(self.p1)?,
                        grad_output,
                        &grad_output.mul(&sig)?,
                    )?
                }
                ExtActivationOp::Softsign => {
                    let one = scalar_const_f64_like(1.0, x)?;
                    let denom = one.add(&x.abs()?)?;
                    grad_output.div(&denom.square()?)?
                }
                ExtActivationOp::LogSigmoid => grad_output.mul(&x.neg()?.sigmoid()?)?,
            };
            return Ok(vec![Some(gx)]);
        }

        let buf = Tensor::with_two_views(grad_output, x, |vg, vx| {
            fire_backend::run_ext_activation_backward(self.op, vg, vx, self.p0, self.p1)
        })?;
        Ok(vec![Some(Tensor::from_storage_buffer(
            buf,
            x.shape().clone(),
            x.dtype(),
        ))])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct PReLUBackward {
    state: SavedSlot<(Tensor, Tensor, SavedTensor, SavedTensor)>,
}

impl GradNode for PReLUBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(x, w, _, _)| vec![x.clone(), w.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (x_orig, w_orig, saved_x, saved_w) = self.state.get()?;
        let need_x = x_orig.requires_grad();
        let need_w = w_orig.requires_grad();
        if !need_x && !need_w {
            return Ok(vec![None, None]);
        }
        let x = saved_x.check_and_get()?;
        let w = saved_w.check_and_get()?;

        if is_grad_enabled() {
            let w_bcast_dims = prelu_broadcast_dims(x.dims(), w.dims());
            let w_bcast = if w.dims() == w_bcast_dims.as_slice() {
                w.clone()
            } else {
                w.reshape(&w_bcast_dims)?
            };
            let pos = x.gt_scalar(0.0)?;
            let gx = if need_x {
                Some(Tensor::where_cond(
                    &pos,
                    grad_output,
                    &grad_output.mul(&w_bcast)?,
                )?)
            } else {
                None
            };
            let gw = if need_w {
                let zero = Tensor::zeros_like(grad_output)?;
                let gw_elem = Tensor::where_cond(&pos, &zero, &x.mul(grad_output)?)?;
                let bcast_shape = Shape::try_new(&w_bcast_dims)?;
                let reduced = reduce_grad_to_shape(&gw_elem, &bcast_shape)?;
                let gw_shaped = if reduced.dims() == w_orig.dims() {
                    reduced
                } else {
                    reduced.reshape(w_orig.dims())?
                };
                Some(gw_shaped)
            } else {
                None
            };
            return Ok(vec![gx, gw]);
        }

        let (gx_buf, gw_buf) = Tensor::with_three_views(grad_output, x, w, |vg, vx, vw| {
            fire_backend::run_prelu_backward(vg, vx, vw)
        })?;
        let gx = need_x.then(|| Tensor::from_storage_buffer(gx_buf, x.shape().clone(), x.dtype()));
        let gw = need_w.then(|| Tensor::from_storage_buffer(gw_buf, w.shape().clone(), w.dtype()));
        Ok(vec![gx, gw])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

fn prelu_broadcast_dims(x_dims: &[usize], w_dims: &[usize]) -> Vec<usize> {
    let w_numel: usize = w_dims.iter().copied().product();
    if w_numel == 1 {
        if x_dims.is_empty() {
            Vec::new()
        } else {
            vec![1usize; x_dims.len()]
        }
    } else {
        let mut dims = vec![1usize; x_dims.len()];
        dims[1] = w_numel;
        dims
    }
}

fn apply_ext_activation(x: &Tensor, op: ExtActivationOp, p0: f64, p1: f64) -> FireResult<Tensor> {
    validate_float_dtype("activation", x)?;
    let out_buf = x.with_view(|vx| fire_backend::run_ext_activation(op, vx, p0, p1))?;
    let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && x.requires_grad() {
        Some(Arc::new(ExtActivationBackward {
            op,
            p0,
            p1,
            state: SavedSlot::new((x.clone(), SavedTensor::save(x)?)),
        }))
    } else {
        None
    };
    Ok(Tensor::from_buffer_with_grad(
        out_buf,
        x.shape().clone(),
        x.dtype(),
        grad_fn,
    ))
}

// ============================================================================
// Public Free Functions
// ============================================================================

/// Pads trailing 1D (`pad.len() == 2`), 2D (`pad.len() == 4`), or 3D (`pad.len() == 6`) dimensions
/// of `x` in `Constant`, `Reflect`, `Replicate`, or `Circular` mode, matching PyTorch `F.pad`.
///
/// `pad` pairs follow PyTorch's last-dimension-first convention:
/// `[left, right]` (1D), `[left, right, top, bottom]` (2D), `[left, right, top, bottom, front, back]` (3D).
pub fn pad_with_mode(x: &Tensor, pad: &[isize], mode: PadMode, value: f64) -> FireResult<Tensor> {
    validate_float_dtype("pad_with_mode", x)?;
    if mode == PadMode::Constant {
        return x.pad(pad, value);
    }
    let (out_shape, out_buf) =
        x.with_view(|vx| fire_backend::run_pad_mode(vx, pad, mode, value))?;
    let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && x.requires_grad() {
        Some(Arc::new(PadModeBackward {
            input: SavedSlot::new(x.clone()),
            in_shape: x.shape().clone(),
            pad: pad.to_vec(),
            mode,
        }))
    } else {
        None
    };
    Ok(Tensor::from_buffer_with_grad(
        out_buf,
        out_shape,
        x.dtype(),
        grad_fn,
    ))
}

/// Elementwise LeakyReLU: `x` if `x > 0`, else `negative_slope * x` (PyTorch default `0.01`).
pub fn leaky_relu(x: &Tensor, negative_slope: f64) -> FireResult<Tensor> {
    apply_ext_activation(x, ExtActivationOp::LeakyRelu, negative_slope, 0.0)
}

/// Elementwise ELU: `x` if `x > 0`, else `alpha * (exp(x) - 1)` (PyTorch default `alpha = 1.0`).
pub fn elu(x: &Tensor, alpha: f64) -> FireResult<Tensor> {
    apply_ext_activation(x, ExtActivationOp::Elu, alpha, 0.0)
}

/// Elementwise SELU using exact PyTorch 2.14.1 IEEE-754 `SELU_SCALE` and `SELU_ALPHA`.
pub fn selu(x: &Tensor) -> FireResult<Tensor> {
    apply_ext_activation(x, ExtActivationOp::Selu, 0.0, 0.0)
}

/// Elementwise CELU: `max(0, x) + min(0, alpha * (exp(x / alpha) - 1))`.
///
/// Rejects `alpha == 0.0` (or `NaN`) with `FireError::InvalidArgument`.
pub fn celu(x: &Tensor, alpha: f64) -> FireResult<Tensor> {
    apply_ext_activation(x, ExtActivationOp::Celu, alpha, 0.0)
}

/// Elementwise Mish: `x * tanh(softplus(x))`, numerically stable for large `|x|`.
pub fn mish(x: &Tensor) -> FireResult<Tensor> {
    apply_ext_activation(x, ExtActivationOp::Mish, 0.0, 0.0)
}

/// Elementwise Hardswish: `0` if `x <= -3`, `x` if `x >= 3`, else `x * (x + 3) / 6`.
pub fn hardswish(x: &Tensor) -> FireResult<Tensor> {
    apply_ext_activation(x, ExtActivationOp::Hardswish, 0.0, 0.0)
}

/// Elementwise Hardsigmoid: `0` if `x <= -3`, `1` if `x >= 3`, else `x / 6 + 0.5`.
pub fn hardsigmoid(x: &Tensor) -> FireResult<Tensor> {
    apply_ext_activation(x, ExtActivationOp::Hardsigmoid, 0.0, 0.0)
}

/// Elementwise Hardtanh clamping `x` to `[min_val, max_val]`.
///
/// Rejects `min_val > max_val` (or `NaN` bounds) with `FireError::InvalidArgument`.
pub fn hardtanh(x: &Tensor, min_val: f64, max_val: f64) -> FireResult<Tensor> {
    apply_ext_activation(x, ExtActivationOp::Hardtanh, min_val, max_val)
}

/// Elementwise Softplus: `x` when `x * beta > threshold`, else `log1p(exp(x * beta)) / beta`.
///
/// Rejects `beta == 0.0` (or `NaN`) with `FireError::InvalidArgument`.
pub fn softplus(x: &Tensor, beta: f64, threshold: f64) -> FireResult<Tensor> {
    apply_ext_activation(x, ExtActivationOp::Softplus, beta, threshold)
}

/// Elementwise Softsign: `x / (1 + |x|)`.
pub fn softsign(x: &Tensor) -> FireResult<Tensor> {
    apply_ext_activation(x, ExtActivationOp::Softsign, 0.0, 0.0)
}

/// Elementwise LogSigmoid: numerically stable `-softplus(-x) = min(x, 0) - log1p(exp(-|x|))`.
pub fn logsigmoid(x: &Tensor) -> FireResult<Tensor> {
    apply_ext_activation(x, ExtActivationOp::LogSigmoid, 0.0, 0.0)
}

/// Elementwise Parametric ReLU (`PReLU`), differentiable with respect to both `x` and `weight`.
///
/// `weight` must be a 1-element scalar (`[]` or `[1]`) or 1D `[C]` where `C = x.dims()[1]`
/// for `x.rank() >= 2` (for 0D/1D inputs, PyTorch 2.14.1 requires `weight.numel() == 1`).
pub fn prelu(x: &Tensor, weight: &Tensor) -> FireResult<Tensor> {
    validate_same_device("prelu", x, weight)?;
    validate_same_dtype("prelu", x, weight)?;
    validate_float_dtype("prelu", x)?;
    let out_buf = Tensor::with_two_views(x, weight, fire_backend::run_prelu)?;
    let need_grad = is_grad_enabled() && (x.requires_grad() || weight.requires_grad());
    let grad_fn: Option<Arc<dyn GradNode>> = if need_grad {
        Some(Arc::new(PReLUBackward {
            state: SavedSlot::new((
                x.clone(),
                weight.clone(),
                SavedTensor::save(x)?,
                SavedTensor::save(weight)?,
            )),
        }))
    } else {
        None
    };
    Ok(Tensor::from_buffer_with_grad(
        out_buf,
        x.shape().clone(),
        x.dtype(),
        grad_fn,
    ))
}

/// Gated Linear Unit (`GLU`): splits `x` into two equal halves `(a, b)` along `dim` and
/// returns `a * sigmoid(b)`.
///
/// Rejects 0-D inputs, out-of-range `dim`, and odd `x.dims()[dim]` with `FireError::InvalidArgument`.
pub fn glu(x: &Tensor, dim: isize) -> FireResult<Tensor> {
    validate_float_dtype("glu", x)?;
    let d = x.shape().resolve_dim(dim)?;
    let axis_len = x.dims()[d];
    if !axis_len.is_multiple_of(2) {
        return Err(FireError::InvalidArgument(format!(
            "glu: dimension {d} size ({axis_len}) must be even for shape {}",
            x.shape()
        )));
    }
    let half = axis_len / 2;
    let a = x.narrow(d as isize, 0, half)?;
    let b = x.narrow(d as isize, half, half)?;
    a.mul(&b.sigmoid()?)
}

// ============================================================================
// Inherent `Tensor` Methods
// ============================================================================

impl Tensor {
    /// Pads trailing 1D/2D/3D dimensions in `Constant`, `Reflect`, `Replicate`, or `Circular` mode.
    pub fn pad_with_mode(&self, pad: &[isize], mode: PadMode, value: f64) -> FireResult<Self> {
        pad_with_mode(self, pad, mode, value)
    }

    /// Elementwise LeakyReLU activation.
    pub fn leaky_relu(&self, negative_slope: f64) -> FireResult<Self> {
        leaky_relu(self, negative_slope)
    }

    /// Elementwise ELU activation.
    pub fn elu(&self, alpha: f64) -> FireResult<Self> {
        elu(self, alpha)
    }

    /// Elementwise SELU activation with exact PyTorch 2.14.1 constants.
    pub fn selu(&self) -> FireResult<Self> {
        selu(self)
    }

    /// Elementwise CELU activation (`alpha != 0.0`).
    pub fn celu(&self, alpha: f64) -> FireResult<Self> {
        celu(self, alpha)
    }

    /// Elementwise numerically stable Mish activation.
    pub fn mish(&self) -> FireResult<Self> {
        mish(self)
    }

    /// Elementwise Hardswish activation.
    pub fn hardswish(&self) -> FireResult<Self> {
        hardswish(self)
    }

    /// Elementwise Hardsigmoid activation.
    pub fn hardsigmoid(&self) -> FireResult<Self> {
        hardsigmoid(self)
    }

    /// Elementwise Hardtanh activation clamping to `[min_val, max_val]`.
    pub fn hardtanh(&self, min_val: f64, max_val: f64) -> FireResult<Self> {
        hardtanh(self, min_val, max_val)
    }

    /// Elementwise Softplus activation (`beta != 0.0`).
    pub fn softplus(&self, beta: f64, threshold: f64) -> FireResult<Self> {
        softplus(self, beta, threshold)
    }

    /// Elementwise Softsign activation.
    pub fn softsign(&self) -> FireResult<Self> {
        softsign(self)
    }

    /// Elementwise numerically stable LogSigmoid activation.
    pub fn logsigmoid(&self) -> FireResult<Self> {
        logsigmoid(self)
    }

    /// Elementwise Parametric ReLU (`PReLU`) differentiable with respect to both `self` and `weight`.
    pub fn prelu(&self, weight: &Tensor) -> FireResult<Self> {
        prelu(self, weight)
    }

    /// Gated Linear Unit (`GLU`) along `dim`.
    pub fn glu(&self, dim: isize) -> FireResult<Self> {
        glu(self, dim)
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autograd::grad_ext;
    use crate::ops::gradcheck::{gradcheck, GradcheckConfig};
    use fire_types::{DType, Device};

    fn assert_close_f64(label: &str, got: &[f64], expected: &[f64], tol: f64) {
        assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
        for (i, (&a, &b)) in got.iter().zip(expected).enumerate() {
            assert!(
                (a - b).abs() <= tol,
                "{label}[{i}]: got {a:.12}, expected {b:.12} (diff={:.3e}, tol={tol:.3e})",
                (a - b).abs()
            );
        }
    }

    fn assert_close_f32(label: &str, got: &[f32], expected: &[f32], tol: f32) {
        assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
        for (i, (&a, &b)) in got.iter().zip(expected).enumerate() {
            assert!(
                (a - b).abs() <= tol,
                "{label}[{i}]: got {a}, expected {b} (diff={}, tol={tol})",
                (a - b).abs()
            );
        }
    }

    #[test]
    fn pad_mode_forward_1d_2d_3d_parity() -> FireResult<()> {
        // 1D: [1, 2, 3, 4], pad = [2, 1]
        let x1 = Tensor::from_f64(&[1.0, 2.0, 3.0, 4.0], &[1, 4], Device::Cpu)?;
        assert_close_f64(
            "reflect1d",
            &x1.pad_with_mode(&[2, 1], PadMode::Reflect, 0.0)?
                .to_f64_vec()?,
            &[3.0, 2.0, 1.0, 2.0, 3.0, 4.0, 3.0],
            1e-12,
        );
        assert_close_f64(
            "replicate1d",
            &x1.pad_with_mode(&[2, 1], PadMode::Replicate, 0.0)?
                .to_f64_vec()?,
            &[1.0, 1.0, 1.0, 2.0, 3.0, 4.0, 4.0],
            1e-12,
        );
        assert_close_f64(
            "circular1d",
            &x1.pad_with_mode(&[2, 1], PadMode::Circular, 0.0)?
                .to_f64_vec()?,
            &[3.0, 4.0, 1.0, 2.0, 3.0, 4.0, 1.0],
            1e-12,
        );
        assert_close_f64(
            "constant1d",
            &x1.pad_with_mode(&[2, 1], PadMode::Constant, -5.0)?
                .to_f64_vec()?,
            &[-5.0, -5.0, 1.0, 2.0, 3.0, 4.0, -5.0],
            1e-12,
        );

        // 2D: [[1, 2, 3], [4, 5, 6]], pad = [1, 1, 1, 1]
        let x2 = Tensor::from_f64(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[1, 1, 2, 3], Device::Cpu)?;
        let r2 = x2.pad_with_mode(&[1, 1, 1, 1], PadMode::Reflect, 0.0)?;
        assert_eq!(r2.dims(), &[1, 1, 4, 5]);
        assert_close_f64(
            "reflect2d",
            &r2.to_f64_vec()?,
            &[
                5.0, 4.0, 5.0, 6.0, 5.0, // row -1 -> row 1
                2.0, 1.0, 2.0, 3.0, 2.0, // row 0
                5.0, 4.0, 5.0, 6.0, 5.0, // row 1
                2.0, 1.0, 2.0, 3.0, 2.0, // row 2 -> row 0
            ],
            1e-12,
        );

        let c2 = x2.pad_with_mode(&[1, 2, 1, 0], PadMode::Circular, 0.0)?;
        assert_eq!(c2.dims(), &[1, 1, 3, 6]);
        assert_close_f64(
            "circular2d",
            &c2.to_f64_vec()?,
            &[
                6.0, 4.0, 5.0, 6.0, 4.0, 5.0, // row -1 -> row 1
                3.0, 1.0, 2.0, 3.0, 1.0, 2.0, // row 0
                6.0, 4.0, 5.0, 6.0, 4.0, 5.0, // row 1
            ],
            1e-12,
        );

        // 3D: [1, 1, 2, 2, 2], pad = [1, 1, 1, 0, 1, 1]
        let x3 = Tensor::from_f64(
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            &[1, 1, 2, 2, 2],
            Device::Cpu,
        )?;
        let rep3 = x3.pad_with_mode(&[1, 1, 1, 0, 1, 1], PadMode::Replicate, 0.0)?;
        assert_eq!(rep3.dims(), &[1, 1, 4, 3, 4]);
        let ref3 = x3.pad_with_mode(&[1, 1, 1, 1, 1, 1], PadMode::Reflect, 0.0)?;
        assert_eq!(ref3.dims(), &[1, 1, 4, 4, 4]);
        Ok(())
    }

    #[test]
    fn pad_mode_gradcheck_and_create_graph() -> FireResult<()> {
        let cfg = GradcheckConfig::default();

        // 1D, 2D, 3D gradcheck across all 4 modes
        let x1 = Tensor::from_f64(&[0.5, -1.2, 2.3, 0.8], &[1, 4], Device::Cpu)?
            .with_requires_grad(true);
        for mode in [
            PadMode::Constant,
            PadMode::Reflect,
            PadMode::Replicate,
            PadMode::Circular,
        ] {
            gradcheck(|xs| pad_with_mode(&xs[0], &[2, 1], mode, 0.25), &[&x1], cfg)?;
        }

        let x2 = Tensor::from_f64(&[0.1, 0.2, 0.3, 0.4, 0.5, 0.6], &[1, 1, 2, 3], Device::Cpu)?
            .with_requires_grad(true);
        for mode in [PadMode::Reflect, PadMode::Replicate, PadMode::Circular] {
            gradcheck(
                |xs| pad_with_mode(&xs[0], &[1, 2, 1, 1], mode, 0.0),
                &[&x2],
                cfg,
            )?;
        }

        let x3 = Tensor::from_f64(
            &[0.3, -0.4, 0.7, 1.1, -0.2, 0.9, 0.5, -0.6],
            &[1, 1, 2, 2, 2],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        for mode in [PadMode::Reflect, PadMode::Replicate, PadMode::Circular] {
            gradcheck(
                |xs| pad_with_mode(&xs[0], &[1, 1, 1, 0, 1, 1], mode, 0.0),
                &[&x3],
                cfg,
            )?;
        }

        // Higher-order create_graph=true for Reflect: p = pad(x, [1, 1], Reflect)
        // x = [a, b, c] => p = [b, a, b, c, b], sum(p^3) = a^3 + 3*b^3 + c^3
        // g1 = [3a^2, 9b^2, 3c^2], g2 = [6a, 18b, 6c].
        let xc = Tensor::from_f64(&[1.0, 2.0, 3.0], &[1, 3], Device::Cpu)?.with_requires_grad(true);
        let p = xc.pad_with_mode(&[1, 1], PadMode::Reflect, 0.0)?;
        let y = p.mul(&p)?.mul(&p)?.sum_dims(&[], false)?;
        let g1 = grad_ext(&[y], std::slice::from_ref(&xc), None, false, true, false)?[0]
            .clone()
            .ok_or_else(|| FireError::InvalidArgument("missing g1".into()))?;
        assert!(g1.requires_grad());
        assert_close_f64("reflect.g1", &g1.to_f64_vec()?, &[3.0, 36.0, 27.0], 1e-9);
        let g2 = grad_ext(
            &[g1.sum_dims(&[], false)?],
            &[xc],
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .ok_or_else(|| FireError::InvalidArgument("missing g2".into()))?;
        assert_close_f64("reflect.g2", &g2.to_f64_vec()?, &[6.0, 36.0, 18.0], 1e-9);
        Ok(())
    }

    #[test]
    fn activations_forward_parity_and_stability() -> FireResult<()> {
        let xs = [-4.0_f64, -1.5, -0.25, 0.0, 0.5, 2.0, 4.0];
        let t = Tensor::from_f64(&xs, &[7], Device::Cpu)?;

        // LeakyReLU
        let exp_lrelu: Vec<f64> = xs
            .iter()
            .map(|&x| if x > 0.0 { x } else { 0.01 * x })
            .collect();
        assert_close_f64(
            "leaky_relu",
            &t.leaky_relu(0.01)?.to_f64_vec()?,
            &exp_lrelu,
            1e-12,
        );

        // ELU
        let exp_elu: Vec<f64> = xs
            .iter()
            .map(|&x| if x > 0.0 { x } else { 1.5 * x.exp_m1() })
            .collect();
        assert_close_f64("elu", &t.elu(1.5)?.to_f64_vec()?, &exp_elu, 1e-12);

        // SELU
        let exp_selu: Vec<f64> = xs
            .iter()
            .map(|&x| {
                if x > 0.0 {
                    SELU_SCALE * x
                } else {
                    SELU_SCALE * SELU_ALPHA * x.exp_m1()
                }
            })
            .collect();
        assert_close_f64("selu", &t.selu()?.to_f64_vec()?, &exp_selu, 1e-12);

        // CELU
        let alpha = 2.0;
        let exp_celu: Vec<f64> = xs
            .iter()
            .map(|&x| x.max(0.0) + (alpha * (x / alpha).exp_m1()).min(0.0))
            .collect();
        assert_close_f64("celu", &t.celu(alpha)?.to_f64_vec()?, &exp_celu, 1e-12);

        // Mish including large |x| stability
        let extreme = Tensor::from_f64(&[-1000.0, -50.0, 0.0, 50.0, 1000.0], &[5], Device::Cpu)?;
        let mish_ext = extreme.mish()?.to_f64_vec()?;
        assert_close_f64(
            "mish_extreme",
            &mish_ext,
            &[0.0, 0.0, 0.0, 50.0, 1000.0],
            1e-12,
        );

        // Hardswish
        let exp_hswish: Vec<f64> = xs
            .iter()
            .map(|&x| {
                if x <= -3.0 {
                    0.0
                } else if x >= 3.0 {
                    x
                } else {
                    x * (x + 3.0) / 6.0
                }
            })
            .collect();
        assert_close_f64(
            "hardswish",
            &t.hardswish()?.to_f64_vec()?,
            &exp_hswish,
            1e-12,
        );

        // Hardsigmoid
        let exp_hsig: Vec<f64> = xs
            .iter()
            .map(|&x| {
                if x <= -3.0 {
                    0.0
                } else if x >= 3.0 {
                    1.0
                } else {
                    x / 6.0 + 0.5
                }
            })
            .collect();
        assert_close_f64(
            "hardsigmoid",
            &t.hardsigmoid()?.to_f64_vec()?,
            &exp_hsig,
            1e-12,
        );

        // Hardtanh
        let exp_htanh: Vec<f64> = xs.iter().map(|&x| x.clamp(-1.0, 1.0)).collect();
        assert_close_f64(
            "hardtanh",
            &t.hardtanh(-1.0, 1.0)?.to_f64_vec()?,
            &exp_htanh,
            1e-12,
        );

        // Softplus (with threshold transition)
        let sp_in = Tensor::from_f64(&[-2.0, 0.0, 5.0, 25.0], &[4], Device::Cpu)?;
        let exp_sp = [
            (-2.0_f64).exp().ln_1p(),
            2.0_f64.ln(),
            5.0 + (-5.0_f64).exp().ln_1p(),
            25.0,
        ];
        assert_close_f64(
            "softplus",
            &sp_in.softplus(1.0, 20.0)?.to_f64_vec()?,
            &exp_sp,
            1e-12,
        );

        // Softsign
        let exp_ss: Vec<f64> = xs.iter().map(|&x| x / (1.0 + x.abs())).collect();
        assert_close_f64("softsign", &t.softsign()?.to_f64_vec()?, &exp_ss, 1e-12);

        // LogSigmoid including extreme stability
        let ls_ext = extreme.logsigmoid()?.to_f64_vec()?;
        assert_close_f64(
            "logsigmoid_extreme",
            &ls_ext,
            &[-1000.0, -50.0, -2.0_f64.ln(), 0.0, 0.0],
            1e-12,
        );

        // PReLU (scalar, 1D [C], and 3D [N, C, L])
        let w1 = Tensor::from_f64(&[0.25], &[1], Device::Cpu)?;
        let exp_prelu_s: Vec<f64> = xs
            .iter()
            .map(|&x| if x > 0.0 { x } else { 0.25 * x })
            .collect();
        assert_close_f64(
            "prelu_scalar",
            &t.prelu(&w1)?.to_f64_vec()?,
            &exp_prelu_s,
            1e-12,
        );

        let x_3d = Tensor::from_f64(&[-2.0, 3.0, -4.0, 5.0, -6.0, 7.0], &[1, 3, 2], Device::Cpu)?;
        let w_c = Tensor::from_f64(&[0.1, 0.2, 0.3], &[3], Device::Cpu)?;
        assert_close_f64(
            "prelu_channel",
            &x_3d.prelu(&w_c)?.to_f64_vec()?,
            &[-0.2, 3.0, -0.8, 5.0, -1.8, 7.0],
            1e-12,
        );

        // GLU
        let g_in = Tensor::from_f64(&[2.0, -3.0, 0.0, 1.0], &[1, 4], Device::Cpu)?;
        let sig0 = 0.5;
        let sig1 = 1.0 / (1.0 + (-1.0_f64).exp());
        assert_close_f64(
            "glu",
            &g_in.glu(-1)?.to_f64_vec()?,
            &[2.0 * sig0, -3.0 * sig1],
            1e-12,
        );
        Ok(())
    }

    #[test]
    fn activations_f64_gradcheck_all() -> FireResult<()> {
        let cfg = GradcheckConfig::default();
        // Values strictly away from piecewise non-differentiable kinks (-3, -1, 0, 1, 3)
        let x = Tensor::from_f64(&[-3.7, -1.8, -0.4, 0.35, 1.6, 3.8], &[2, 3], Device::Cpu)?
            .with_requires_grad(true);

        gradcheck(|xs| leaky_relu(&xs[0], 0.05), &[&x], cfg)?;
        gradcheck(|xs| elu(&xs[0], 1.2), &[&x], cfg)?;
        gradcheck(|xs| selu(&xs[0]), &[&x], cfg)?;
        gradcheck(|xs| celu(&xs[0], 1.3), &[&x], cfg)?;
        gradcheck(|xs| mish(&xs[0]), &[&x], cfg)?;
        gradcheck(|xs| hardswish(&xs[0]), &[&x], cfg)?;
        gradcheck(|xs| hardsigmoid(&xs[0]), &[&x], cfg)?;
        gradcheck(|xs| hardtanh(&xs[0], -1.0, 1.0), &[&x], cfg)?;
        gradcheck(|xs| softplus(&xs[0], 1.5, 20.0), &[&x], cfg)?;
        gradcheck(|xs| softsign(&xs[0]), &[&x], cfg)?;
        gradcheck(|xs| logsigmoid(&xs[0]), &[&x], cfg)?;

        // PReLU gradcheck wrt BOTH x and weight (1D + scalar weight, 2D [N, C], 3D [N, C, L])
        let w_scalar = Tensor::from_f64(&[0.2], &[1], Device::Cpu)?.with_requires_grad(true);
        gradcheck(|xs| prelu(&xs[0], &xs[1]), &[&x, &w_scalar], cfg)?;

        let w_c =
            Tensor::from_f64(&[0.15, 0.25, 0.35], &[3], Device::Cpu)?.with_requires_grad(true);
        gradcheck(|xs| prelu(&xs[0], &xs[1]), &[&x, &w_c], cfg)?;

        let x1d = Tensor::from_f64(&[-0.8, 0.6, -1.3], &[3], Device::Cpu)?.with_requires_grad(true);
        gradcheck(|xs| prelu(&xs[0], &xs[1]), &[&x1d, &w_scalar], cfg)?;
        assert!(matches!(
            prelu(&x1d, &w_c),
            Err(FireError::ShapeMismatch(_))
        ));

        let x3d = Tensor::from_f64(
            &[
                -0.9, 0.7, -0.3, 1.1, -1.5, 0.4, 0.8, -0.2, 0.5, -0.6, 1.2, -0.4,
            ],
            &[2, 3, 2],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        gradcheck(|xs| prelu(&xs[0], &xs[1]), &[&x3d, &w_c], cfg)?;

        // GLU gradcheck along dim=1 and dim=-1
        let xg = Tensor::from_f64(
            &[0.5, -0.7, 1.1, -0.3, 0.8, 0.2, -1.2, 0.6],
            &[2, 4],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        gradcheck(|xs| glu(&xs[0], -1), &[&xg], cfg)?;
        gradcheck(|xs| glu(&xs[0], 0), &[&xg], cfg)?;

        // Higher-order create_graph=true check on smooth activation (mish & softplus)
        let x2 = Tensor::from_f64(&[-0.5, 0.7], &[2], Device::Cpu)?.with_requires_grad(true);
        let y_sp = x2.softplus(1.0, 20.0)?.sum_dims(&[], false)?;
        let g1 = grad_ext(&[y_sp], std::slice::from_ref(&x2), None, false, true, false)?[0]
            .clone()
            .ok_or_else(|| FireError::InvalidArgument("missing softplus g1".into()))?;
        assert!(g1.requires_grad());
        let g2 = grad_ext(
            &[g1.sum_dims(&[], false)?],
            &[x2],
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .ok_or_else(|| FireError::InvalidArgument("missing softplus g2".into()))?;
        // d^2/dx^2 softplus(x) = sigmoid(x) * (1 - sigmoid(x))
        let exp_g2: Vec<f64> = [-0.5_f64, 0.7]
            .iter()
            .map(|&v| {
                let s = 1.0 / (1.0 + (-v).exp());
                s * (1.0 - s)
            })
            .collect();
        assert_close_f64("softplus.g2", &g2.to_f64_vec()?, &exp_g2, 1e-9);
        Ok(())
    }

    #[test]
    fn elu_selu_celu_create_graph_large_positive_f32_finite() -> FireResult<()> {
        let x_vals = [100.0_f32, -0.5_f32];
        let alpha = 1.2_f64;

        // 1) ELU: y''(100) = 0, y''(-0.5) = alpha * exp(-0.5)
        let x_elu = Tensor::from_f32(&x_vals, &[2], Device::Cpu)?.with_requires_grad(true);
        let y_elu = x_elu.elu(alpha)?.sum_dims(&[], false)?;
        let g1_elu = grad_ext(
            &[y_elu],
            std::slice::from_ref(&x_elu),
            None,
            false,
            true,
            false,
        )?[0]
            .clone()
            .ok_or_else(|| FireError::InvalidArgument("missing elu g1".into()))?;
        let g2_elu = grad_ext(
            &[g1_elu.sum_dims(&[], false)?],
            &[x_elu],
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .ok_or_else(|| FireError::InvalidArgument("missing elu g2".into()))?;
        let g1_elu_v = g1_elu.to_f32_vec()?;
        let g2_elu_v = g2_elu.to_f32_vec()?;
        assert!(
            g1_elu_v.iter().all(|v| v.is_finite()),
            "elu g1: {g1_elu_v:?}"
        );
        assert!(
            g2_elu_v.iter().all(|v| v.is_finite()),
            "elu g2: {g2_elu_v:?}"
        );
        assert_close_f32(
            "elu.g2",
            &g2_elu_v,
            &[0.0, (alpha * (-0.5_f64).exp()) as f32],
            1e-5,
        );

        // 2) SELU: y''(100) = 0, y''(-0.5) = SELU_SCALE * SELU_ALPHA * exp(-0.5)
        let x_selu = Tensor::from_f32(&x_vals, &[2], Device::Cpu)?.with_requires_grad(true);
        let y_selu = x_selu.selu()?.sum_dims(&[], false)?;
        let g1_selu = grad_ext(
            &[y_selu],
            std::slice::from_ref(&x_selu),
            None,
            false,
            true,
            false,
        )?[0]
            .clone()
            .ok_or_else(|| FireError::InvalidArgument("missing selu g1".into()))?;
        let g2_selu = grad_ext(
            &[g1_selu.sum_dims(&[], false)?],
            &[x_selu],
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .ok_or_else(|| FireError::InvalidArgument("missing selu g2".into()))?;
        let g1_selu_v = g1_selu.to_f32_vec()?;
        let g2_selu_v = g2_selu.to_f32_vec()?;
        assert!(
            g1_selu_v.iter().all(|v| v.is_finite()),
            "selu g1: {g1_selu_v:?}"
        );
        assert!(
            g2_selu_v.iter().all(|v| v.is_finite()),
            "selu g2: {g2_selu_v:?}"
        );
        assert_close_f32(
            "selu.g2",
            &g2_selu_v,
            &[0.0, (SELU_SCALE * SELU_ALPHA * (-0.5_f64).exp()) as f32],
            1e-5,
        );

        // 3) CELU: y''(100) = 0, y''(-0.5) = (1 / alpha) * exp(-0.5 / alpha)
        let x_celu = Tensor::from_f32(&x_vals, &[2], Device::Cpu)?.with_requires_grad(true);
        let y_celu = x_celu.celu(alpha)?.sum_dims(&[], false)?;
        let g1_celu = grad_ext(
            &[y_celu],
            std::slice::from_ref(&x_celu),
            None,
            false,
            true,
            false,
        )?[0]
            .clone()
            .ok_or_else(|| FireError::InvalidArgument("missing celu g1".into()))?;
        let g2_celu = grad_ext(
            &[g1_celu.sum_dims(&[], false)?],
            &[x_celu],
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .ok_or_else(|| FireError::InvalidArgument("missing celu g2".into()))?;
        let g1_celu_v = g1_celu.to_f32_vec()?;
        let g2_celu_v = g2_celu.to_f32_vec()?;
        assert!(
            g1_celu_v.iter().all(|v| v.is_finite()),
            "celu g1: {g1_celu_v:?}"
        );
        assert!(
            g2_celu_v.iter().all(|v| v.is_finite()),
            "celu g2: {g2_celu_v:?}"
        );
        assert_close_f32(
            "celu.g2",
            &g2_celu_v,
            &[0.0, ((-0.5_f64 / alpha).exp() / alpha) as f32],
            1e-5,
        );
        Ok(())
    }

    #[test]
    fn activations_and_pad_error_contracts() -> FireResult<()> {
        let x = Tensor::from_f32(&[1.0, 2.0, 3.0], &[1, 3], Device::Cpu)?;
        // Reflect: left >= dim_size or right >= dim_size rejected
        assert!(x.pad_with_mode(&[3, 0], PadMode::Reflect, 0.0).is_err());
        assert!(x.pad_with_mode(&[0, 3], PadMode::Reflect, 0.0).is_err());
        // Circular: left > dim_size or right > dim_size rejected
        assert!(x.pad_with_mode(&[4, 0], PadMode::Circular, 0.0).is_err());
        assert!(x.pad_with_mode(&[0, 4], PadMode::Circular, 0.0).is_err());
        // Replicate: dim_size == 0 rejected
        let empty = Tensor::zeros(&[1, 0], DType::F32, Device::Cpu)?;
        assert!(empty
            .pad_with_mode(&[1, 1], PadMode::Replicate, 0.0)
            .is_err());
        assert!(empty
            .pad_with_mode(&[1, 1], PadMode::Circular, 0.0)
            .is_err());
        // Odd pad length rejected
        assert!(x.pad_with_mode(&[1, 2, 3], PadMode::Reflect, 0.0).is_err());

        // CELU alpha == 0 rejected
        assert!(x.celu(0.0).is_err());
        // Hardtanh min_val > max_val rejected
        assert!(x.hardtanh(2.0, 1.0).is_err());
        // Softplus beta == 0 rejected
        assert!(x.softplus(0.0, 20.0).is_err());
        // GLU odd dim rejected
        assert!(x.glu(-1).is_err());
        // PReLU wrong channel count rejected
        let bad_w = Tensor::from_f32(&[0.1, 0.2], &[2], Device::Cpu)?;
        assert!(x.prelu(&bad_w).is_err());

        // Meta dry-run check
        let xm = Tensor::zeros(&[2, 4, 6], DType::F32, Device::Meta)?;
        assert_eq!(
            xm.pad_with_mode(&[1, 2, 1, 1], PadMode::Reflect, 0.0)?
                .dims(),
            &[2, 6, 9]
        );
        assert_eq!(xm.mish()?.dims(), &[2, 4, 6]);
        assert_eq!(xm.glu(1)?.dims(), &[2, 2, 6]);
        Ok(())
    }

    #[test]
    fn activations_and_pad_igpu_zero_cpu_fallback() -> FireResult<()> {
        if !fire_backend::igpu_is_available() {
            return Ok(());
        }
        let data = [-3.5_f32, -1.2, -0.3, 0.4, 1.8, 3.6, -2.1, 0.9];
        let x_cpu = Tensor::from_f32(&data, &[1, 2, 4], Device::Cpu)?.with_requires_grad(true);
        let w_cpu = Tensor::from_f32(&[0.2, 0.3], &[2], Device::Cpu)?.with_requires_grad(true);

        for dtype in [DType::F32, DType::F16, DType::BF16] {
            let tol = match dtype {
                DType::F32 => 1e-4_f32,
                DType::F16 => 2e-2_f32,
                DType::BF16 => 5e-2_f32,
                _ => 1e-4_f32,
            };
            let x_gpu = x_cpu
                .detach()
                .to_dtype(dtype)?
                .to_device(Device::Igpu)?
                .with_requires_grad(true);
            let w_gpu = w_cpu
                .detach()
                .to_dtype(dtype)?
                .to_device(Device::Igpu)?
                .with_requires_grad(true);

            let before = fire_backend::execution_stats();

            // Padding modes forward + backward on iGPU
            for mode in [PadMode::Reflect, PadMode::Replicate, PadMode::Circular] {
                let yc = x_cpu.pad_with_mode(&[1, 2], mode, 0.0)?;
                let yg = x_gpu.pad_with_mode(&[1, 2], mode, 0.0)?;
                assert_close_f32(
                    &format!("igpu.{dtype}.{mode:?}"),
                    &yg.to_f32_vec()?,
                    &yc.to_f32_vec()?,
                    tol,
                );
                let _ = grad_ext(
                    &[yg.sum_dims(&[], false)?],
                    std::slice::from_ref(&x_gpu),
                    None,
                    false,
                    false,
                    false,
                )?;
            }

            // All 13 activations forward + backward on iGPU
            let acts_cpu: Vec<Tensor> = vec![
                x_cpu.leaky_relu(0.02)?,
                x_cpu.elu(1.0)?,
                x_cpu.selu()?,
                x_cpu.celu(1.2)?,
                x_cpu.mish()?,
                x_cpu.hardswish()?,
                x_cpu.hardsigmoid()?,
                x_cpu.hardtanh(-1.0, 1.0)?,
                x_cpu.softplus(1.0, 20.0)?,
                x_cpu.softsign()?,
                x_cpu.logsigmoid()?,
                x_cpu.prelu(&w_cpu)?,
                x_cpu.glu(-1)?,
            ];
            let acts_gpu: Vec<Tensor> = vec![
                x_gpu.leaky_relu(0.02)?,
                x_gpu.elu(1.0)?,
                x_gpu.selu()?,
                x_gpu.celu(1.2)?,
                x_gpu.mish()?,
                x_gpu.hardswish()?,
                x_gpu.hardsigmoid()?,
                x_gpu.hardtanh(-1.0, 1.0)?,
                x_gpu.softplus(1.0, 20.0)?,
                x_gpu.softsign()?,
                x_gpu.logsigmoid()?,
                x_gpu.prelu(&w_gpu)?,
                x_gpu.glu(-1)?,
            ];
            for (idx, (yc, yg)) in acts_cpu.iter().zip(acts_gpu.iter()).enumerate() {
                assert_close_f32(
                    &format!("igpu_act_{idx}_{dtype}"),
                    &yg.to_f32_vec()?,
                    &yc.to_f32_vec()?,
                    tol,
                );
                let inputs_owned: Vec<Tensor> = if idx == 11 {
                    vec![x_gpu.clone(), w_gpu.clone()]
                } else {
                    vec![x_gpu.clone()]
                };
                let _ = grad_ext(
                    &[yg.sum_dims(&[], false)?],
                    &inputs_owned,
                    None,
                    false,
                    false,
                    false,
                )?;
            }

            let after = fire_backend::execution_stats();
            assert_eq!(
                after.cpu_fallback_ops - before.cpu_fallback_ops,
                0,
                "Expected zero CPU fallback ops on iGPU for {dtype}, got before={before:?} after={after:?}"
            );
            assert!(
                after.igpu_ops > before.igpu_ops,
                "Expected native iGPU ops > 0 for {dtype}, got before={before:?} after={after:?}"
            );
        }
        Ok(())
    }
}
