//! Differentiable tensor ops for packed INT4/NF4 linear, fake quantization (STE),
//! 4D/5D `affine_grid`, and 4D/5D `grid_sample`.

use std::sync::Arc;

pub use fire_backend::{GridSampleMode, GridSamplePaddingMode, NF4_CODEBOOK};
use fire_types::{DType, FireError, FireResult};

use crate::autograd::{is_grad_enabled, GradNode, SavedSlot, SavedTensor};
use crate::ops::{validate_float_dtype, validate_same_device, validate_same_dtype};
use crate::tensor::Tensor;

// ============================================================================
// Validation & Reduction Helpers
// ============================================================================

/// Sums `grad_output` over all leading batch/sequence dimensions down to `bias.shape()`
/// using pure tensor `sum_dim` reductions so bias gradients stay 100% on-device (zero iGPU fallback).
fn reduce_bias_grad(grad_output: &Tensor, bias: &Tensor) -> FireResult<Tensor> {
    let mut cur = grad_output.clone();
    while cur.rank() > bias.rank() {
        cur = cur.sum_dim(0, false)?;
    }
    if cur.shape() != bias.shape() {
        return Err(FireError::ShapeMismatch(format!(
            "reduce_bias_grad: reduced shape {} does not match bias shape {}",
            cur.shape(),
            bias.shape()
        )));
    }
    Ok(cur)
}

fn validate_int4_params(
    op: &str,
    w_packed: &Tensor,
    scales: &Tensor,
    zeros: Option<&Tensor>,
    out_features: usize,
    in_features: usize,
    group_size: usize,
) -> FireResult<()> {
    validate_same_device(op, w_packed, scales)?;
    if let Some(z) = zeros {
        validate_same_device(op, w_packed, z)?;
    }
    if w_packed.dtype() != DType::U8 {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: w_packed must have dtype U8, got {}",
            w_packed.dtype()
        )));
    }
    if scales.dtype() != DType::F32 {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: scales must have dtype F32, got {}",
            scales.dtype()
        )));
    }
    if group_size == 0
        || out_features == 0
        || in_features == 0
        || !in_features.is_multiple_of(group_size)
    {
        return Err(FireError::InvalidArgument(format!(
            "{op}: out_features ({out_features}), in_features ({in_features}), and group_size ({group_size}) must be > 0 and group_size must divide in_features"
        )));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn validate_nf4_params(
    op: &str,
    w_packed: &Tensor,
    absmax: &Tensor,
    dq_scales: Option<&Tensor>,
    out_features: usize,
    in_features: usize,
    block_size: usize,
    dq_block_size: usize,
) -> FireResult<()> {
    validate_same_device(op, w_packed, absmax)?;
    if w_packed.dtype() != DType::U8 {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: w_packed must have dtype U8, got {}",
            w_packed.dtype()
        )));
    }
    if let Some(dq) = dq_scales {
        validate_same_device(op, w_packed, dq)?;
        if absmax.dtype() != DType::U8 {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: absmax must have dtype U8 when dq_scales is provided, got {}",
                absmax.dtype()
            )));
        }
        if dq.dtype() != DType::F32 {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: dq_scales must have dtype F32, got {}",
                dq.dtype()
            )));
        }
        if dq_block_size == 0 {
            return Err(FireError::InvalidArgument(format!(
                "{op}: dq_block_size must be > 0 when dq_scales is provided"
            )));
        }
    } else if absmax.dtype() != DType::F32 {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: absmax must have dtype F32 when dq_scales is None, got {}",
            absmax.dtype()
        )));
    }
    let total = out_features.checked_mul(in_features).ok_or_else(|| {
        FireError::InvalidArgument(format!(
            "{op}: out_features ({out_features}) * in_features ({in_features}) overflows usize"
        ))
    })?;
    if block_size == 0 || total == 0 || !total.is_multiple_of(block_size) {
        return Err(FireError::InvalidArgument(format!(
            "{op}: block_size ({block_size}) and out_features * in_features ({total}) must be > 0 and block_size must divide total"
        )));
    }
    Ok(())
}

fn validate_linear_x_and_bias(
    op: &str,
    x: &Tensor,
    bias: Option<&Tensor>,
    out_features: usize,
    in_features: usize,
) -> FireResult<()> {
    validate_float_dtype(op, x)?;
    if x.rank() == 0 || x.dims()[x.rank() - 1] != in_features {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: expected input with last dim {in_features}, got shape {}",
            x.shape()
        )));
    }
    if let Some(b) = bias {
        validate_same_device(op, x, b)?;
        validate_same_dtype(op, x, b)?;
        if b.rank() != 1 || b.dims()[0] != out_features {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: expected 1D bias of shape [{out_features}], got {}",
                b.shape()
            )));
        }
    }
    Ok(())
}

// ============================================================================
// Autograd Backward Nodes (`SavedSlot` + `SavedTensor` + `release_variables`)
// ============================================================================

type QuantLinearSavedState = (
    Tensor,
    Option<Tensor>,
    Option<SavedTensor>,
    Option<SavedTensor>,
    Option<SavedTensor>,
);

struct Int4LinearBackward {
    state: SavedSlot<QuantLinearSavedState>,
    out_features: usize,
    in_features: usize,
    group_size: usize,
}

impl GradNode for Int4LinearBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(x, bias, _, _, _)| {
                let mut ins = vec![x.clone()];
                if let Some(b) = bias {
                    ins.push(b.clone());
                }
                ins
            })
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (x_orig, bias_orig, saved_w, saved_s, saved_z) = self.state.get()?;
        let gx = if x_orig.requires_grad() {
            let w_saved = saved_w.as_ref().ok_or_else(|| {
                FireError::BackendError("int4_linear_backward missing saved w_packed".into())
            })?;
            let s_saved = saved_s.as_ref().ok_or_else(|| {
                FireError::BackendError("int4_linear_backward missing saved scales".into())
            })?;
            let w = w_saved.check_and_get()?;
            let s = s_saved.check_and_get()?;
            let z = saved_z
                .as_ref()
                .map(SavedTensor::check_and_get)
                .transpose()?;
            let mut refs: Vec<&Tensor> = Vec::with_capacity(4);
            refs.push(grad_output);
            refs.push(w);
            refs.push(s);
            let z_idx = z.map(|t| {
                let idx = refs.len();
                refs.push(t);
                idx
            });
            let gx_buf = Tensor::with_views(&refs, |views| {
                fire_backend::run_int4_linear_backward_x(
                    views[0],
                    views[1],
                    views[2],
                    z_idx.map(|i| views[i]),
                    self.out_features,
                    self.in_features,
                    self.group_size,
                )
            })?;
            Some(Tensor::from_storage_buffer(
                gx_buf,
                x_orig.shape().clone(),
                x_orig.dtype(),
            ))
        } else {
            None
        };

        let mut grads = vec![gx];
        if let Some(b) = &bias_orig {
            let gb = if b.requires_grad() {
                Some(reduce_bias_grad(grad_output, b)?)
            } else {
                None
            };
            grads.push(gb);
        }
        Ok(grads)
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct Nf4LinearBackward {
    state: SavedSlot<QuantLinearSavedState>,
    out_features: usize,
    in_features: usize,
    block_size: usize,
    dq_block_size: usize,
}

impl GradNode for Nf4LinearBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(x, bias, _, _, _)| {
                let mut ins = vec![x.clone()];
                if let Some(b) = bias {
                    ins.push(b.clone());
                }
                ins
            })
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (x_orig, bias_orig, saved_w, saved_absmax, saved_dq) = self.state.get()?;
        let gx = if x_orig.requires_grad() {
            let w_saved = saved_w.as_ref().ok_or_else(|| {
                FireError::BackendError("nf4_linear_backward missing saved w_packed".into())
            })?;
            let a_saved = saved_absmax.as_ref().ok_or_else(|| {
                FireError::BackendError("nf4_linear_backward missing saved absmax".into())
            })?;
            let w = w_saved.check_and_get()?;
            let absmax = a_saved.check_and_get()?;
            let dq = saved_dq
                .as_ref()
                .map(SavedTensor::check_and_get)
                .transpose()?;
            let mut refs: Vec<&Tensor> = Vec::with_capacity(4);
            refs.push(grad_output);
            refs.push(w);
            refs.push(absmax);
            let dq_idx = dq.map(|t| {
                let idx = refs.len();
                refs.push(t);
                idx
            });
            let gx_buf = Tensor::with_views(&refs, |views| {
                fire_backend::run_nf4_linear_backward_x(
                    views[0],
                    views[1],
                    views[2],
                    dq_idx.map(|i| views[i]),
                    self.out_features,
                    self.in_features,
                    self.block_size,
                    self.dq_block_size,
                )
            })?;
            Some(Tensor::from_storage_buffer(
                gx_buf,
                x_orig.shape().clone(),
                x_orig.dtype(),
            ))
        } else {
            None
        };

        let mut grads = vec![gx];
        if let Some(b) = &bias_orig {
            let gb = if b.requires_grad() {
                Some(reduce_bias_grad(grad_output, b)?)
            } else {
                None
            };
            grads.push(gb);
        }
        Ok(grads)
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct FakeQuantPerTensorBackward {
    state: SavedSlot<(Tensor, SavedTensor)>,
    scale: f64,
    zero_point: i32,
    quant_min: i32,
    quant_max: i32,
}

impl GradNode for FakeQuantPerTensorBackward {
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
        let gx_buf = Tensor::with_two_views(grad_output, x, |vgo, vx| {
            fire_backend::run_fake_quantize_per_tensor_backward(
                vgo,
                vx,
                self.scale,
                self.zero_point,
                self.quant_min,
                self.quant_max,
            )
        })?;
        Ok(vec![Some(Tensor::from_storage_buffer(
            gx_buf,
            x_orig.shape().clone(),
            x_orig.dtype(),
        ))])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct FakeQuantPerChannelBackward {
    state: SavedSlot<(Tensor, SavedTensor, SavedTensor, SavedTensor)>,
    axis: usize,
    quant_min: i32,
    quant_max: i32,
}

impl GradNode for FakeQuantPerChannelBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(x, _, _, _)| vec![x.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (x_orig, saved_x, saved_scale, saved_zp) = self.state.get()?;
        if !x_orig.requires_grad() {
            return Ok(vec![None]);
        }
        let x = saved_x.check_and_get()?;
        let scale = saved_scale.check_and_get()?;
        let zp = saved_zp.check_and_get()?;
        let gx_buf = Tensor::with_views(&[grad_output, x, scale, zp], |views| {
            fire_backend::run_fake_quantize_per_channel_backward(
                views[0],
                views[1],
                views[2],
                views[3],
                self.axis,
                self.quant_min,
                self.quant_max,
            )
        })?;
        Ok(vec![Some(Tensor::from_storage_buffer(
            gx_buf,
            x_orig.shape().clone(),
            x_orig.dtype(),
        ))])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct AffineGridBackward {
    theta: SavedSlot<Tensor>,
    size: Vec<usize>,
    align_corners: bool,
}

impl GradNode for AffineGridBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.theta.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let theta_orig = self.theta.get()?;
        if !theta_orig.requires_grad() {
            return Ok(vec![None]);
        }
        let (gt_shape, gt_buf) = grad_output.with_view(|vgo| {
            fire_backend::run_affine_grid_backward(vgo, &self.size, self.align_corners)
        })?;
        Ok(vec![Some(Tensor::from_storage_buffer(
            gt_buf,
            gt_shape,
            theta_orig.dtype(),
        ))])
    }

    fn release_variables(&self) {
        self.theta.release();
    }
}

struct GridSampleBackward {
    state: SavedSlot<(Tensor, Tensor, SavedTensor, SavedTensor)>,
    mode: GridSampleMode,
    padding_mode: GridSamplePaddingMode,
    align_corners: bool,
}

impl GradNode for GridSampleBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(inp, grd, _, _)| vec![inp.clone(), grd.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (input_orig, grid_orig, saved_input, saved_grid) = self.state.get()?;
        let need_input = input_orig.requires_grad();
        let need_grid = grid_orig.requires_grad();
        if !need_input && !need_grid {
            return Ok(vec![None, None]);
        }
        let inp = saved_input.check_and_get()?;
        let grd = saved_grid.check_and_get()?;
        let (gi_buf, gg_buf) = Tensor::with_three_views(grad_output, inp, grd, |vgo, vi, vg| {
            fire_backend::run_grid_sample_backward(
                vgo,
                vi,
                vg,
                self.mode,
                self.padding_mode,
                self.align_corners,
                need_input,
                need_grid,
            )
        })?;

        let gi = if need_input {
            let buf = gi_buf.ok_or_else(|| {
                FireError::BackendError(
                    "grid_sample_backward omitted required input gradient".into(),
                )
            })?;
            Some(Tensor::from_storage_buffer(
                buf,
                inp.shape().clone(),
                inp.dtype(),
            ))
        } else {
            None
        };

        let gg = if need_grid {
            let buf = gg_buf.ok_or_else(|| {
                FireError::BackendError(
                    "grid_sample_backward omitted required grid gradient".into(),
                )
            })?;
            Some(Tensor::from_storage_buffer(
                buf,
                grd.shape().clone(),
                grd.dtype(),
            ))
        } else {
            None
        };

        Ok(vec![gi, gg])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

// ============================================================================
// Public `Tensor` Operations
// ============================================================================

impl Tensor {
    /// Dequantizes a packed 4-bit integer (`U8`, 2 nibbles/byte) weight tensor (`self`)
    /// into `[out_features, in_features]` of `out_dtype`, supporting symmetric (`zeros = None`)
    /// and asymmetric (`zeros = Some(...)`) per-group quantization.
    pub fn int4_dequant(
        &self,
        scales: &Tensor,
        zeros: Option<&Tensor>,
        out_features: usize,
        in_features: usize,
        group_size: usize,
        out_dtype: DType,
    ) -> FireResult<Self> {
        validate_int4_params(
            "int4_dequant",
            self,
            scales,
            zeros,
            out_features,
            in_features,
            group_size,
        )?;
        if !out_dtype.is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "int4_dequant: out_dtype must be floating-point, got {out_dtype}"
            )));
        }

        let (out_shape, out_buf) = match zeros {
            Some(z) => Tensor::with_three_views(self, scales, z, |vw, vs, vz| {
                fire_backend::run_int4_dequant(
                    vw,
                    vs,
                    Some(vz),
                    out_features,
                    in_features,
                    group_size,
                    out_dtype,
                )
            })?,
            None => Tensor::with_two_views(self, scales, |vw, vs| {
                fire_backend::run_int4_dequant(
                    vw,
                    vs,
                    None,
                    out_features,
                    in_features,
                    group_size,
                    out_dtype,
                )
            })?,
        };
        Ok(Self::from_storage_buffer(out_buf, out_shape, out_dtype))
    }

    /// Fused weight-only INT4 quantized linear projection `self @ dequant(w_packed)^T + bias`.
    ///
    /// Differentiable with respect to `self` (via `run_int4_linear_backward_x`, zero iGPU fallback)
    /// and `bias` (via on-device `sum_dim` reduction over leading dimensions).
    #[allow(clippy::too_many_arguments)]
    pub fn int4_linear(
        &self,
        w_packed: &Tensor,
        scales: &Tensor,
        zeros: Option<&Tensor>,
        bias: Option<&Tensor>,
        out_features: usize,
        in_features: usize,
        group_size: usize,
    ) -> FireResult<Self> {
        validate_linear_x_and_bias("int4_linear", self, bias, out_features, in_features)?;
        validate_same_device("int4_linear", self, w_packed)?;
        validate_int4_params(
            "int4_linear",
            w_packed,
            scales,
            zeros,
            out_features,
            in_features,
            group_size,
        )?;

        let mut refs: Vec<&Tensor> = Vec::with_capacity(5);
        refs.push(self);
        refs.push(w_packed);
        refs.push(scales);
        let zeros_idx = zeros.map(|t| {
            let idx = refs.len();
            refs.push(t);
            idx
        });
        let bias_idx = bias.map(|t| {
            let idx = refs.len();
            refs.push(t);
            idx
        });

        let (out_shape, out_buf) = Tensor::with_views(&refs, |views| {
            fire_backend::run_int4_linear(
                views[0],
                views[1],
                views[2],
                zeros_idx.map(|i| views[i]),
                bias_idx.map(|i| views[i]),
                out_features,
                in_features,
                group_size,
            )
        })?;

        let need_x = self.requires_grad();
        let need_bias = bias.is_some_and(Tensor::requires_grad);
        let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && (need_x || need_bias) {
            let (saved_w, saved_s, saved_z) = if need_x {
                (
                    Some(SavedTensor::save(w_packed)?),
                    Some(SavedTensor::save(scales)?),
                    zeros.map(SavedTensor::save).transpose()?,
                )
            } else {
                (None, None, None)
            };
            Some(Arc::new(Int4LinearBackward {
                state: SavedSlot::new((self.clone(), bias.cloned(), saved_w, saved_s, saved_z)),
                out_features,
                in_features,
                group_size,
            }))
        } else {
            None
        };

        Ok(Self::from_buffer_with_grad(
            out_buf,
            out_shape,
            self.dtype(),
            grad_fn,
        ))
    }

    /// Dequantizes a packed QLoRA NormalFloat-4 (`U8`, 2 nibbles/byte) weight tensor (`self`)
    /// into `[out_features, in_features]` of `out_dtype`, supporting both single quantization
    /// (`dq_scales = None`) and double quantization (`dq_scales = Some(...)`).
    #[allow(clippy::too_many_arguments)]
    pub fn nf4_dequant(
        &self,
        absmax: &Tensor,
        dq_scales: Option<&Tensor>,
        out_features: usize,
        in_features: usize,
        block_size: usize,
        dq_block_size: usize,
        out_dtype: DType,
    ) -> FireResult<Self> {
        validate_nf4_params(
            "nf4_dequant",
            self,
            absmax,
            dq_scales,
            out_features,
            in_features,
            block_size,
            dq_block_size,
        )?;
        if !out_dtype.is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "nf4_dequant: out_dtype must be floating-point, got {out_dtype}"
            )));
        }

        let (out_shape, out_buf) = match dq_scales {
            Some(dq) => Tensor::with_three_views(self, absmax, dq, |vw, va, vdq| {
                fire_backend::run_nf4_dequant(
                    vw,
                    va,
                    Some(vdq),
                    out_features,
                    in_features,
                    block_size,
                    dq_block_size,
                    out_dtype,
                )
            })?,
            None => Tensor::with_two_views(self, absmax, |vw, va| {
                fire_backend::run_nf4_dequant(
                    vw,
                    va,
                    None,
                    out_features,
                    in_features,
                    block_size,
                    dq_block_size,
                    out_dtype,
                )
            })?,
        };
        Ok(Self::from_storage_buffer(out_buf, out_shape, out_dtype))
    }

    /// Fused weight-only QLoRA NF4 quantized linear projection `self @ dequant_nf4(w_packed)^T + bias`.
    ///
    /// Differentiable with respect to `self` (via `run_nf4_linear_backward_x`, zero iGPU fallback)
    /// and `bias` (via on-device `sum_dim` reduction over leading dimensions).
    #[allow(clippy::too_many_arguments)]
    pub fn nf4_linear(
        &self,
        w_packed: &Tensor,
        absmax: &Tensor,
        dq_scales: Option<&Tensor>,
        bias: Option<&Tensor>,
        out_features: usize,
        in_features: usize,
        block_size: usize,
        dq_block_size: usize,
    ) -> FireResult<Self> {
        validate_linear_x_and_bias("nf4_linear", self, bias, out_features, in_features)?;
        validate_same_device("nf4_linear", self, w_packed)?;
        validate_nf4_params(
            "nf4_linear",
            w_packed,
            absmax,
            dq_scales,
            out_features,
            in_features,
            block_size,
            dq_block_size,
        )?;

        let mut refs: Vec<&Tensor> = Vec::with_capacity(5);
        refs.push(self);
        refs.push(w_packed);
        refs.push(absmax);
        let dq_idx = dq_scales.map(|t| {
            let idx = refs.len();
            refs.push(t);
            idx
        });
        let bias_idx = bias.map(|t| {
            let idx = refs.len();
            refs.push(t);
            idx
        });

        let (out_shape, out_buf) = Tensor::with_views(&refs, |views| {
            fire_backend::run_nf4_linear(
                views[0],
                views[1],
                views[2],
                dq_idx.map(|i| views[i]),
                bias_idx.map(|i| views[i]),
                out_features,
                in_features,
                block_size,
                dq_block_size,
            )
        })?;

        let need_x = self.requires_grad();
        let need_bias = bias.is_some_and(Tensor::requires_grad);
        let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && (need_x || need_bias) {
            let (saved_w, saved_a, saved_dq) = if need_x {
                (
                    Some(SavedTensor::save(w_packed)?),
                    Some(SavedTensor::save(absmax)?),
                    dq_scales.map(SavedTensor::save).transpose()?,
                )
            } else {
                (None, None, None)
            };
            Some(Arc::new(Nf4LinearBackward {
                state: SavedSlot::new((self.clone(), bias.cloned(), saved_w, saved_a, saved_dq)),
                out_features,
                in_features,
                block_size,
                dq_block_size,
            }))
        } else {
            None
        };

        Ok(Self::from_buffer_with_grad(
            out_buf,
            out_shape,
            self.dtype(),
            grad_fn,
        ))
    }

    /// Per-tensor affine fake quantization matching `torch.fake_quantize_per_tensor_affine`
    /// with Straight-Through Estimator (STE) gradients inside `[quant_min, quant_max]`.
    pub fn fake_quantize_per_tensor_affine(
        &self,
        scale: f64,
        zero_point: i32,
        quant_min: i32,
        quant_max: i32,
    ) -> FireResult<Self> {
        validate_float_dtype("fake_quantize_per_tensor_affine", self)?;
        if !scale.is_finite() || scale <= 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "fake_quantize_per_tensor_affine: scale must be finite and > 0.0, got {scale}"
            )));
        }
        if quant_min > quant_max {
            return Err(FireError::InvalidArgument(format!(
                "fake_quantize_per_tensor_affine: quant_min ({quant_min}) must be <= quant_max ({quant_max})"
            )));
        }
        if zero_point < quant_min || zero_point > quant_max {
            return Err(FireError::InvalidArgument(format!(
                "fake_quantize_per_tensor_affine: zero_point ({zero_point}) must be within [quant_min={quant_min}, quant_max={quant_max}]"
            )));
        }

        let out_buf = self.with_view(|vx| {
            fire_backend::run_fake_quantize_per_tensor(vx, scale, zero_point, quant_min, quant_max)
        })?;

        let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && self.requires_grad() {
            let saved_x = SavedTensor::save(self)?;
            Some(Arc::new(FakeQuantPerTensorBackward {
                state: SavedSlot::new((self.clone(), saved_x)),
                scale,
                zero_point,
                quant_min,
                quant_max,
            }))
        } else {
            None
        };

        Ok(Self::from_buffer_with_grad(
            out_buf,
            self.shape().clone(),
            self.dtype(),
            grad_fn,
        ))
    }

    /// Per-channel affine fake quantization matching `torch.fake_quantize_per_channel_affine`
    /// with negative `axis` normalization and Straight-Through Estimator (STE) gradients.
    pub fn fake_quantize_per_channel_affine(
        &self,
        scale: &Tensor,
        zero_point: &Tensor,
        axis: isize,
        quant_min: i32,
        quant_max: i32,
    ) -> FireResult<Self> {
        validate_float_dtype("fake_quantize_per_channel_affine", self)?;
        validate_same_device("fake_quantize_per_channel_affine", self, scale)?;
        validate_same_device("fake_quantize_per_channel_affine", self, zero_point)?;
        if quant_min > quant_max {
            return Err(FireError::InvalidArgument(format!(
                "fake_quantize_per_channel_affine: quant_min ({quant_min}) must be <= quant_max ({quant_max})"
            )));
        }
        let axis_u = self.shape().resolve_dim(axis)?;
        let channels = self.dims()[axis_u];
        if scale.rank() != 1 || scale.dims()[0] != channels {
            return Err(FireError::ShapeMismatch(format!(
                "fake_quantize_per_channel_affine: scale must be 1D with length {channels} along axis {axis_u}, got {}",
                scale.shape()
            )));
        }
        if zero_point.rank() != 1 || zero_point.dims()[0] != channels {
            return Err(FireError::ShapeMismatch(format!(
                "fake_quantize_per_channel_affine: zero_point must be 1D with length {channels} along axis {axis_u}, got {}",
                zero_point.shape()
            )));
        }
        if !scale.dtype().is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "fake_quantize_per_channel_affine: scale must be floating-point, got {}",
                scale.dtype()
            )));
        }
        if !(matches!(zero_point.dtype(), DType::I32 | DType::I64)
            || zero_point.dtype().is_floating_point())
        {
            return Err(FireError::DTypeMismatch(format!(
                "fake_quantize_per_channel_affine: zero_point must be I32, I64, or floating-point, got {}",
                zero_point.dtype()
            )));
        }

        let out_buf = Tensor::with_three_views(self, scale, zero_point, |vx, vs, vz| {
            fire_backend::run_fake_quantize_per_channel(vx, vs, vz, axis_u, quant_min, quant_max)
        })?;

        let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && self.requires_grad() {
            let saved_x = SavedTensor::save(self)?;
            let saved_scale = SavedTensor::save(scale)?;
            let saved_zp = SavedTensor::save(zero_point)?;
            Some(Arc::new(FakeQuantPerChannelBackward {
                state: SavedSlot::new((self.clone(), saved_x, saved_scale, saved_zp)),
                axis: axis_u,
                quant_min,
                quant_max,
            }))
        } else {
            None
        };

        Ok(Self::from_buffer_with_grad(
            out_buf,
            self.shape().clone(),
            self.dtype(),
            grad_fn,
        ))
    }

    /// Generates a 2D (`[N, H, W, 2]`) or 3D (`[N, D, H, W, 3]`) sampling grid from a batch
    /// of affine transformation matrices `self` (`[N, 2, 3]` for 4D `size = [N, C, H, W]`
    /// or `[N, 3, 4]` for 5D `size = [N, C, D, H, W]`), matching `torch.nn.functional.affine_grid`.
    pub fn affine_grid(&self, size: &[usize], align_corners: bool) -> FireResult<Self> {
        validate_float_dtype("affine_grid", self)?;
        let (rows, cols) = match size.len() {
            4 => (2usize, 3usize),
            5 => (3usize, 4usize),
            other => {
                return Err(FireError::InvalidArgument(format!(
                    "affine_grid: size must be 4D or 5D, got {other}D ({size:?})"
                )));
            }
        };
        if size.contains(&0) {
            return Err(FireError::InvalidArgument(format!(
                "affine_grid: expected non-zero positive output size, got {size:?}"
            )));
        }
        let expected_theta = [size[0], rows, cols];
        if self.dims() != expected_theta {
            return Err(FireError::ShapeMismatch(format!(
                "affine_grid: expected theta shape {expected_theta:?} for size {size:?}, got {}",
                self.shape()
            )));
        }

        let (out_shape, out_buf) =
            self.with_view(|vt| fire_backend::run_affine_grid(vt, size, align_corners))?;

        let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && self.requires_grad() {
            Some(Arc::new(AffineGridBackward {
                theta: SavedSlot::new(self.clone()),
                size: size.to_vec(),
                align_corners,
            }))
        } else {
            None
        };

        Ok(Self::from_buffer_with_grad(
            out_buf,
            out_shape,
            self.dtype(),
            grad_fn,
        ))
    }

    /// Samples spatial (4D `[N, C, H_in, W_in]` with `[N, H_out, W_out, 2]` grid) or volumetric
    /// (5D `[N, C, D_in, H_in, W_in]` with `[N, D_out, H_out, W_out, 3]` grid) tensors using
    /// `mode` (`Bilinear`, `Nearest`, `Bicubic`) and `padding_mode` (`Zeros`, `Border`, `Reflection`),
    /// matching `torch.nn.functional.grid_sample`.
    ///
    /// Differentiable with respect to both `self` (`input`) and `grid`.
    pub fn grid_sample(
        &self,
        grid: &Tensor,
        mode: GridSampleMode,
        padding_mode: GridSamplePaddingMode,
        align_corners: bool,
    ) -> FireResult<Self> {
        validate_same_device("grid_sample", self, grid)?;
        validate_same_dtype("grid_sample", self, grid)?;
        validate_float_dtype("grid_sample", self)?;

        match self.rank() {
            4 => {
                if grid.rank() != 4 || grid.dims()[0] != self.dims()[0] || grid.dims()[3] != 2 {
                    return Err(FireError::ShapeMismatch(format!(
                        "grid_sample: expected 4D grid of shape [{}, H_out, W_out, 2] for 4D input {}, got {}",
                        self.dims()[0],
                        self.shape(),
                        grid.shape()
                    )));
                }
                if self.dims()[2] == 0 || self.dims()[3] == 0 {
                    return Err(FireError::InvalidArgument(format!(
                        "grid_sample: expected non-empty input spatial dimensions, got {}",
                        self.shape()
                    )));
                }
            }
            5 => {
                if mode == GridSampleMode::Bicubic {
                    return Err(FireError::InvalidArgument(
                        "grid_sample: bicubic mode only supports 4D inputs, not 5D".into(),
                    ));
                }
                if grid.rank() != 5 || grid.dims()[0] != self.dims()[0] || grid.dims()[4] != 3 {
                    return Err(FireError::ShapeMismatch(format!(
                        "grid_sample: expected 5D grid of shape [{}, D_out, H_out, W_out, 3] for 5D input {}, got {}",
                        self.dims()[0],
                        self.shape(),
                        grid.shape()
                    )));
                }
                if self.dims()[2] == 0 || self.dims()[3] == 0 || self.dims()[4] == 0 {
                    return Err(FireError::InvalidArgument(format!(
                        "grid_sample: expected non-empty input spatial dimensions, got {}",
                        self.shape()
                    )));
                }
            }
            other => {
                return Err(FireError::InvalidArgument(format!(
                    "grid_sample: expected 4D or 5D input, got {other}D shape {}",
                    self.shape()
                )));
            }
        }

        let (out_shape, out_buf) = Tensor::with_two_views(self, grid, |vi, vg| {
            fire_backend::run_grid_sample(vi, vg, mode, padding_mode, align_corners)
        })?;

        let grad_fn: Option<Arc<dyn GradNode>> =
            if is_grad_enabled() && (self.requires_grad() || grid.requires_grad()) {
                let saved_input = SavedTensor::save(self)?;
                let saved_grid = SavedTensor::save(grid)?;
                Some(Arc::new(GridSampleBackward {
                    state: SavedSlot::new((self.clone(), grid.clone(), saved_input, saved_grid)),
                    mode,
                    padding_mode,
                    align_corners,
                }))
            } else {
                None
            };

        Ok(Self::from_buffer_with_grad(
            out_buf,
            out_shape,
            self.dtype(),
            grad_fn,
        ))
    }
}

// ============================================================================
// Comprehensive Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autograd::{grad, no_grad};
    use crate::ops::gradcheck::{gradcheck, GradcheckConfig};
    use fire_types::Device;

    fn f64_tensor(data: &[f64], shape: &[usize], req_grad: bool) -> Tensor {
        Tensor::from_f64(data, shape, Device::Cpu)
            .unwrap()
            .with_requires_grad(req_grad)
    }

    fn f32_tensor(data: &[f32], shape: &[usize], dev: Device, req_grad: bool) -> Tensor {
        Tensor::from_f32(data, shape, dev)
            .unwrap()
            .with_requires_grad(req_grad)
    }

    fn i32_tensor(data: &[i32], shape: &[usize], dev: Device) -> Tensor {
        Tensor::from_i32(data, shape, dev).unwrap()
    }

    fn u8_tensor(data: &[u8], shape: &[usize], dev: Device) -> Tensor {
        Tensor::from_bytes(data, shape, DType::U8, dev).unwrap()
    }

    fn assert_close_f64(actual: &[f64], expected: &[f64], tol: f64, label: &str) {
        assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
        for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (a - e).abs() <= tol,
                "{label}[{i}]: actual={a:.10e}, expected={e:.10e}, diff={:.10e} > tol={tol:.2e}",
                (a - e).abs()
            );
        }
    }

    fn assert_close_f32(actual: &[f32], expected: &[f32], tol: f32, label: &str) {
        assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
        for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (a - e).abs() <= tol,
                "{label}[{i}]: actual={a:.6e}, expected={e:.6e}, diff={:.6e} > tol={tol:.2e}",
                (a - e).abs()
            );
        }
    }

    fn weighted_backward(y: &Tensor) {
        let proj_vals: Vec<f32> = (0..y.numel())
            .map(|i| ((i as f32 + 1.0) * 0.37 + 77.0 * 1.13).sin())
            .collect();
        let proj = Tensor::from_f32(&proj_vals, y.dims(), y.device()).unwrap();
        y.mul(&proj)
            .unwrap()
            .sum_dims(&[], false)
            .unwrap()
            .backward()
            .unwrap();
    }

    /// Quantizes `[out_f, in_f]` weights into packed symmetric INT4 (`U8` `[out_f, in_f.div_ceil(2)]`)
    /// and per-group `F32` scales `[out_f, in_f / group_size]`.
    fn pack_int4_symmetric(
        weights: &[f32],
        out_f: usize,
        in_f: usize,
        group_size: usize,
        dev: Device,
    ) -> (Tensor, Tensor) {
        let num_groups = in_f / group_size;
        let packed_cols = in_f.div_ceil(2);
        let mut packed = vec![0u8; out_f * packed_cols];
        let mut scales = Vec::with_capacity(out_f * num_groups);

        for o in 0..out_f {
            for g in 0..num_groups {
                let start = o * in_f + g * group_size;
                let grp = &weights[start..start + group_size];
                let max_abs = grp.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
                let scale = if max_abs > 0.0 { max_abs / 7.0 } else { 1.0 };
                scales.push(scale);
                for (i, &val) in grp.iter().enumerate() {
                    let col = g * group_size + i;
                    let q = (val / scale).round_ties_even().clamp(-7.0, 7.0) as i32;
                    let nib = ((q + 8) as u8) & 0x0F;
                    let byte_idx = o * packed_cols + (col / 2);
                    if col.is_multiple_of(2) {
                        packed[byte_idx] |= nib;
                    } else {
                        packed[byte_idx] |= nib << 4;
                    }
                }
            }
        }
        (
            u8_tensor(&packed, &[out_f, packed_cols], dev),
            f32_tensor(&scales, &[out_f, num_groups], dev, false),
        )
    }

    /// Quantizes `[out_f, in_f]` weights into packed asymmetric INT4 (`U8`), `F32` scales,
    /// and `U8` zero-points `[out_f, in_f / group_size]`.
    fn pack_int4_asymmetric(
        weights: &[f32],
        out_f: usize,
        in_f: usize,
        group_size: usize,
        dev: Device,
    ) -> (Tensor, Tensor, Tensor) {
        let num_groups = in_f / group_size;
        let packed_cols = in_f.div_ceil(2);
        let mut packed = vec![0u8; out_f * packed_cols];
        let mut scales = Vec::with_capacity(out_f * num_groups);
        let mut zeros = Vec::with_capacity(out_f * num_groups);

        for o in 0..out_f {
            for g in 0..num_groups {
                let start = o * in_f + g * group_size;
                let grp = &weights[start..start + group_size];
                let min_v = grp.iter().copied().fold(f32::INFINITY, f32::min);
                let max_v = grp.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let span = max_v - min_v;
                let scale = if span > 0.0 { span / 15.0 } else { 1.0 };
                let zp = (-min_v / scale).round_ties_even().clamp(0.0, 15.0) as u8;
                scales.push(scale);
                zeros.push(zp);
                for (i, &val) in grp.iter().enumerate() {
                    let col = g * group_size + i;
                    let q = (val / scale + f32::from(zp))
                        .round_ties_even()
                        .clamp(0.0, 15.0) as u8;
                    let nib = q & 0x0F;
                    let byte_idx = o * packed_cols + (col / 2);
                    if col.is_multiple_of(2) {
                        packed[byte_idx] |= nib;
                    } else {
                        packed[byte_idx] |= nib << 4;
                    }
                }
            }
        }
        (
            u8_tensor(&packed, &[out_f, packed_cols], dev),
            f32_tensor(&scales, &[out_f, num_groups], dev, false),
            u8_tensor(&zeros, &[out_f, num_groups], dev),
        )
    }

    /// Quantizes `[out_f, in_f]` weights into packed QLoRA NF4 (`U8`), `absmax`, and optional
    /// double-quant superblock `dq_scales`.
    fn pack_nf4(
        weights: &[f32],
        out_f: usize,
        in_f: usize,
        block_size: usize,
        double_quant: bool,
        dq_block_size: usize,
        dev: Device,
    ) -> (Tensor, Tensor, Option<Tensor>) {
        let total = out_f * in_f;
        let num_blocks = total / block_size;
        let mut packed = vec![0u8; total.div_ceil(2)];
        let mut absmax_f32 = Vec::with_capacity(num_blocks);

        for b in 0..num_blocks {
            let start = b * block_size;
            let blk = &weights[start..start + block_size];
            let amax = blk.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
            absmax_f32.push(amax);
            for (i, &val) in blk.iter().enumerate() {
                let idx = if amax == 0.0 {
                    7u8
                } else {
                    let norm = val / amax;
                    let mut best = 0u8;
                    let mut best_d = f32::INFINITY;
                    for (ci, &cb) in NF4_CODEBOOK.iter().enumerate() {
                        let d = (norm - cb).abs();
                        if d < best_d {
                            best_d = d;
                            best = ci as u8;
                        }
                    }
                    best
                };
                let elem = start + i;
                if elem.is_multiple_of(2) {
                    packed[elem / 2] |= idx & 0x0F;
                } else {
                    packed[elem / 2] |= (idx & 0x0F) << 4;
                }
            }
        }

        let w_t = u8_tensor(&packed, &[packed.len()], dev);
        if double_quant {
            let num_sb = num_blocks.div_ceil(dq_block_size);
            let mut dq_scales = Vec::with_capacity(num_sb);
            let mut absmax_u8 = Vec::with_capacity(num_blocks);
            for sb in 0..num_sb {
                let s = sb * dq_block_size;
                let e = (s + dq_block_size).min(num_blocks);
                let chunk = &absmax_f32[s..e];
                let sb_max = chunk.iter().copied().fold(0.0f32, f32::max);
                let s2 = if sb_max > 0.0 { sb_max / 255.0 } else { 1.0 };
                dq_scales.push(s2);
                for &v in chunk {
                    let q = (v / s2).round_ties_even().clamp(0.0, 255.0) as u8;
                    absmax_u8.push(q);
                }
            }
            (
                w_t,
                u8_tensor(&absmax_u8, &[num_blocks], dev),
                Some(f32_tensor(&dq_scales, &[num_sb], dev, false)),
            )
        } else {
            (
                w_t,
                f32_tensor(&absmax_f32, &[num_blocks], dev, false),
                None,
            )
        }
    }

    // ---------------- INT4 Dequant & Linear + F64 Gradcheck ----------------

    #[test]
    fn test_int4_dequant_and_linear_symmetric_asymmetric_and_gradcheck() {
        let out_f = 3usize;
        let in_f = 8usize;
        let group_size = 4usize;
        let w_vals: Vec<f32> = (0..out_f * in_f)
            .map(|i| ((i as f32) * 0.41 - 4.7).sin() * 1.8)
            .collect();
        let x2_vals: Vec<f64> = (0..2 * in_f)
            .map(|i| ((i as f64) * 0.29 - 1.3).cos() * 0.9)
            .collect();
        let x3_vals: Vec<f64> = (0..2 * 3 * in_f)
            .map(|i| ((i as f64) * 0.17 + 0.4).sin() * 0.7)
            .collect();
        let b_vals = [0.25f64, -0.6, 0.15];

        // Symmetric INT4
        let (wp_sym, sc_sym) = pack_int4_symmetric(&w_vals, out_f, in_f, group_size, Device::Cpu);
        let w_hat_sym = wp_sym
            .int4_dequant(&sc_sym, None, out_f, in_f, group_size, DType::F64)
            .unwrap();
        assert_eq!(w_hat_sym.dims(), &[out_f, in_f]);
        assert_eq!(w_hat_sym.dtype(), DType::F64);

        let x2 = f64_tensor(&x2_vals, &[2, in_f], true);
        let bias = f64_tensor(&b_vals, &[out_f], true);
        let y_sym = x2
            .int4_linear(&wp_sym, &sc_sym, None, Some(&bias), out_f, in_f, group_size)
            .unwrap();
        let y_ref = x2
            .matmul(&w_hat_sym.transpose(0, 1).unwrap())
            .unwrap()
            .add(&bias)
            .unwrap();
        assert_close_f64(
            &y_sym.to_f64_vec().unwrap(),
            &y_ref.to_f64_vec().unwrap(),
            1e-11,
            "int4 symmetric linear vs dequant+matmul",
        );

        gradcheck(
            |ins| {
                ins[0].int4_linear(
                    &wp_sym,
                    &sc_sym,
                    None,
                    Some(&ins[1]),
                    out_f,
                    in_f,
                    group_size,
                )
            },
            &[&x2, &bias],
            GradcheckConfig::default(),
        )
        .unwrap();

        // Asymmetric INT4 + 3D input + non-contiguous transposed view
        let (wp_asym, sc_asym, zp_asym) =
            pack_int4_asymmetric(&w_vals, out_f, in_f, group_size, Device::Cpu);
        let w_hat_asym = wp_asym
            .int4_dequant(
                &sc_asym,
                Some(&zp_asym),
                out_f,
                in_f,
                group_size,
                DType::F64,
            )
            .unwrap();
        let x3 = f64_tensor(&x3_vals, &[2, 3, in_f], true);
        let y_asym = x3
            .int4_linear(
                &wp_asym,
                &sc_asym,
                Some(&zp_asym),
                Some(&bias),
                out_f,
                in_f,
                group_size,
            )
            .unwrap();
        let y_asym_ref = x3
            .matmul(&w_hat_asym.transpose(0, 1).unwrap())
            .unwrap()
            .add(&bias)
            .unwrap();
        assert_close_f64(
            &y_asym.to_f64_vec().unwrap(),
            &y_asym_ref.to_f64_vec().unwrap(),
            1e-11,
            "int4 asymmetric 3D linear vs dequant+matmul",
        );

        gradcheck(
            |ins| {
                ins[0].int4_linear(
                    &wp_asym,
                    &sc_asym,
                    Some(&zp_asym),
                    Some(&ins[1]),
                    out_f,
                    in_f,
                    group_size,
                )
            },
            &[&x3, &bias],
            GradcheckConfig::default(),
        )
        .unwrap();

        // Partial requires_grad: bias only (x frozen) & x only (bias None)
        let x_frozen = f64_tensor(&x2_vals, &[2, in_f], false);
        let b_only = f64_tensor(&b_vals, &[out_f], true);
        gradcheck(
            |ins| {
                x_frozen.int4_linear(
                    &wp_sym,
                    &sc_sym,
                    None,
                    Some(&ins[0]),
                    out_f,
                    in_f,
                    group_size,
                )
            },
            &[&b_only],
            GradcheckConfig::default(),
        )
        .unwrap();

        // Non-contiguous strided input
        let x_t_base = f64_tensor(&x2_vals, &[in_f, 2], true);
        gradcheck(
            |ins| {
                let xt = ins[0].transpose(0, 1)?;
                xt.int4_linear(&wp_sym, &sc_sym, None, None, out_f, in_f, group_size)
            },
            &[&x_t_base],
            GradcheckConfig::default(),
        )
        .unwrap();
    }

    // ---------------- NF4 Dequant & Linear + F64 Gradcheck ----------------

    #[test]
    fn test_nf4_dequant_and_linear_single_double_quant_and_gradcheck() {
        let out_f = 4usize;
        let in_f = 8usize;
        let block_size = 4usize;
        let dq_block_size = 4usize;
        let w_vals: Vec<f32> = (0..out_f * in_f)
            .map(|i| ((i as f32) * 0.53 - 2.1).cos() * 1.4)
            .collect();
        let x2_vals: Vec<f64> = (0..2 * in_f)
            .map(|i| ((i as f64) * 0.31 + 0.2).sin() * 0.8)
            .collect();
        let x3_vals: Vec<f64> = (0..2 * 2 * in_f)
            .map(|i| ((i as f64) * 0.23 - 0.7).cos() * 0.6)
            .collect();
        let b_vals = [0.1f64, -0.35, 0.42, -0.18];

        // Single-quant NF4
        let (wp_sq, am_sq, dq_none) = pack_nf4(
            &w_vals,
            out_f,
            in_f,
            block_size,
            false,
            dq_block_size,
            Device::Cpu,
        );
        assert!(dq_none.is_none());
        let w_hat_sq = wp_sq
            .nf4_dequant(
                &am_sq,
                None,
                out_f,
                in_f,
                block_size,
                dq_block_size,
                DType::F64,
            )
            .unwrap();
        assert_eq!(w_hat_sq.dims(), &[out_f, in_f]);

        let x2 = f64_tensor(&x2_vals, &[2, in_f], true);
        let bias = f64_tensor(&b_vals, &[out_f], true);
        let y_sq = x2
            .nf4_linear(
                &wp_sq,
                &am_sq,
                None,
                Some(&bias),
                out_f,
                in_f,
                block_size,
                dq_block_size,
            )
            .unwrap();
        let y_sq_ref = x2
            .matmul(&w_hat_sq.transpose(0, 1).unwrap())
            .unwrap()
            .add(&bias)
            .unwrap();
        assert_close_f64(
            &y_sq.to_f64_vec().unwrap(),
            &y_sq_ref.to_f64_vec().unwrap(),
            1e-11,
            "nf4 single-quant linear vs dequant+matmul",
        );

        gradcheck(
            |ins| {
                ins[0].nf4_linear(
                    &wp_sq,
                    &am_sq,
                    None,
                    Some(&ins[1]),
                    out_f,
                    in_f,
                    block_size,
                    dq_block_size,
                )
            },
            &[&x2, &bias],
            GradcheckConfig::default(),
        )
        .unwrap();

        // Double-quant NF4 + 3D input
        let (wp_dq, am_dq, dq_scales) = pack_nf4(
            &w_vals,
            out_f,
            in_f,
            block_size,
            true,
            dq_block_size,
            Device::Cpu,
        );
        let dq_s = dq_scales.as_ref().unwrap();
        let w_hat_dq = wp_dq
            .nf4_dequant(
                &am_dq,
                Some(dq_s),
                out_f,
                in_f,
                block_size,
                dq_block_size,
                DType::F64,
            )
            .unwrap();
        let x3 = f64_tensor(&x3_vals, &[2, 2, in_f], true);
        let y_dq = x3
            .nf4_linear(
                &wp_dq,
                &am_dq,
                Some(dq_s),
                Some(&bias),
                out_f,
                in_f,
                block_size,
                dq_block_size,
            )
            .unwrap();
        let y_dq_ref = x3
            .matmul(&w_hat_dq.transpose(0, 1).unwrap())
            .unwrap()
            .add(&bias)
            .unwrap();
        assert_close_f64(
            &y_dq.to_f64_vec().unwrap(),
            &y_dq_ref.to_f64_vec().unwrap(),
            1e-11,
            "nf4 double-quant 3D linear vs dequant+matmul",
        );

        gradcheck(
            |ins| {
                ins[0].nf4_linear(
                    &wp_dq,
                    &am_dq,
                    Some(dq_s),
                    Some(&ins[1]),
                    out_f,
                    in_f,
                    block_size,
                    dq_block_size,
                )
            },
            &[&x3, &bias],
            GradcheckConfig::default(),
        )
        .unwrap();
    }

    // ---------------- Fake Quantize Per-Tensor & Per-Channel ----------------

    #[test]
    fn test_fake_quantize_per_tensor_forward_ste_and_gradcheck() {
        let scale = 0.25f64;
        let zp = 2i32;
        let qmin = -4i32;
        let qmax = 5i32;
        // Effective unclamped q = round(x / 0.25) + 2 in [-4, 5] => x in [-1.5, 0.75]
        let x_vals = [-3.0, -1.75, -1.5, -0.5, 0.0, 0.37, 0.75, 1.0, 2.5];
        let x = f64_tensor(&x_vals, &[3, 3], true);
        let y = x
            .fake_quantize_per_tensor_affine(scale, zp, qmin, qmax)
            .unwrap();

        let expected_y: Vec<f64> = x_vals
            .iter()
            .map(|&v| {
                let q = (v / scale).round_ties_even() as i32 + zp;
                let qc = q.clamp(qmin, qmax);
                f64::from(qc - zp) * scale
            })
            .collect();
        assert_close_f64(
            &y.to_f64_vec().unwrap(),
            &expected_y,
            1e-12,
            "fake_quant_per_tensor fwd",
        );

        // Analytical STE mask check (including exact q == qmin and q == qmax boundaries)
        let go_vals: Vec<f64> = (0..9).map(|i| (i as f64 + 1.0) * 0.3 - 1.1).collect();
        let go = f64_tensor(&go_vals, &[3, 3], false);
        let gx = grad(&[&y], &[&x], Some(&[go]), false, false).unwrap()[0]
            .clone()
            .unwrap();
        let expected_gx: Vec<f64> = x_vals
            .iter()
            .zip(&go_vals)
            .map(|(&v, &g)| {
                let q = (v / scale).round_ties_even() as i32 + zp;
                if q >= qmin && q <= qmax {
                    g
                } else {
                    0.0
                }
            })
            .collect();
        assert_close_f64(
            &gx.to_f64_vec().unwrap(),
            &expected_gx,
            1e-12,
            "fake_quant_per_tensor STE backward",
        );

        // F64 finite-difference gradcheck at step = scale (exact linear STE envelope on both
        // interior points with margin >= scale and deeply saturated points).
        let x_gc = f64_tensor(&[-4.0, -0.75, -0.25, 0.0, 0.25, 3.0], &[2, 3], true);
        gradcheck(
            |ins| ins[0].fake_quantize_per_tensor_affine(scale, zp, qmin, qmax),
            &[&x_gc],
            GradcheckConfig {
                eps: scale,
                atol: 1e-10,
                rtol: 1e-6,
            },
        )
        .unwrap();

        // 0-D scalar support
        let xs = f64_tensor(&[0.3], &[], true);
        let ys = xs
            .fake_quantize_per_tensor_affine(0.25, 0, -128, 127)
            .unwrap();
        assert_eq!(ys.dims(), &[] as &[usize]);
        assert_close_f64(&ys.to_f64_vec().unwrap(), &[0.25], 1e-12, "fq scalar");
    }

    #[test]
    fn test_fake_quantize_per_channel_forward_ste_negative_axis_and_gradcheck() {
        let scales = f64_tensor(&[0.25, 0.5, 0.125], &[3], false);
        let zps = i32_tensor(&[0, 2, -3], &[3], Device::Cpu);
        let qmin = -10i32;
        let qmax = 10i32;

        // Shape [2, 3, 2]: channel axis = 1 (equivalent to axis = -2)
        // Each channel includes both interior and deeply clamped elements.
        let x_vals = [
            // n=0, c=0 (s=0.25, zp=0, range [-2.5, 2.5])
            0.25, 5.0, // n=0, c=1 (s=0.5, zp=2, range [-6.0, 4.0])
            -0.5, -10.0, // n=0, c=2 (s=0.125, zp=-3, range [-0.875, 1.625])
            0.25, 4.0, // n=1, c=0
            -0.5, -5.0, // n=1, c=1
            0.5, 8.0, // n=1, c=2
            0.0, -3.5,
        ];
        let x_pos = f64_tensor(&x_vals, &[2, 3, 2], true);
        let x_neg = f64_tensor(&x_vals, &[2, 3, 2], true);

        let y_pos = x_pos
            .fake_quantize_per_channel_affine(&scales, &zps, 1, qmin, qmax)
            .unwrap();
        let y_neg = x_neg
            .fake_quantize_per_channel_affine(&scales, &zps, -2, qmin, qmax)
            .unwrap();
        assert_close_f64(
            &y_pos.to_f64_vec().unwrap(),
            &y_neg.to_f64_vec().unwrap(),
            1e-12,
            "fake_quant_per_channel axis 1 vs -2",
        );

        let go_vals: Vec<f64> = (0..12).map(|i| ((i as f64) + 1.0) * 0.21 - 0.8).collect();
        let go = f64_tensor(&go_vals, &[2, 3, 2], false);
        let gx_pos = grad(
            &[&y_pos],
            &[&x_pos],
            Some(std::slice::from_ref(&go)),
            false,
            false,
        )
        .unwrap()[0]
            .clone()
            .unwrap();
        let gx_neg = grad(&[&y_neg], &[&x_neg], Some(&[go]), false, false).unwrap()[0]
            .clone()
            .unwrap();
        assert_close_f64(
            &gx_pos.to_f64_vec().unwrap(),
            &gx_neg.to_f64_vec().unwrap(),
            1e-12,
            "fake_quant_per_channel grad axis 1 vs -2",
        );

        let sc_arr = [0.25f64, 0.5, 0.125];
        let zp_arr = [0i32, 2, -3];
        let mut expected_y = Vec::with_capacity(12);
        let mut expected_gx = Vec::with_capacity(12);
        for (idx, (&v, &g)) in x_vals.iter().zip(&go_vals).enumerate() {
            let c = (idx / 2) % 3;
            let s = sc_arr[c];
            let zp = zp_arr[c];
            let q = (v / s).round_ties_even() as i32 + zp;
            let qc = q.clamp(qmin, qmax);
            expected_y.push(f64::from(qc - zp) * s);
            expected_gx.push(if q >= qmin && q <= qmax { g } else { 0.0 });
        }
        assert_close_f64(
            &y_pos.to_f64_vec().unwrap(),
            &expected_y,
            1e-12,
            "fake_quant_per_channel exact fwd",
        );
        assert_close_f64(
            &gx_pos.to_f64_vec().unwrap(),
            &expected_gx,
            1e-12,
            "fake_quant_per_channel exact STE bwd",
        );

        // F64 finite-difference gradcheck with eps = 0.5 (integer multiple of every channel scale:
        // 0.5/0.25 = 2, 0.5/0.5 = 1, 0.5/0.125 = 4) covering interior & clamped elements.
        gradcheck(
            |ins| ins[0].fake_quantize_per_channel_affine(&scales, &zps, -2, qmin, qmax),
            &[&x_neg],
            GradcheckConfig {
                eps: 0.5,
                atol: 1e-10,
                rtol: 1e-6,
            },
        )
        .unwrap();
    }

    // ---------------- Affine Grid 4D & 5D + F64 Gradcheck ----------------

    #[test]
    fn test_affine_grid_4d_and_5d_forward_and_gradcheck() {
        // 4D affine_grid: [N=2, 2, 3], size=[2, 3, 4, 5]
        let theta4_vals = [
            0.9, -0.15, 0.12, 0.18, 0.85, -0.08, // batch 0
            1.1, 0.05, -0.2, -0.1, 0.95, 0.14, // batch 1
        ];
        let theta4 = f64_tensor(&theta4_vals, &[2, 2, 3], true);
        for align_corners in [false, true] {
            let g4 = theta4.affine_grid(&[2, 3, 4, 5], align_corners).unwrap();
            assert_eq!(g4.dims(), &[2, 4, 5, 2]);
            gradcheck(
                |ins| ins[0].affine_grid(&[2, 3, 4, 5], align_corners),
                &[&theta4],
                GradcheckConfig::default(),
            )
            .unwrap();
        }

        // Exact analytical forward check for identity 4D affine_grid (align_corners=true & false)
        let id4 = f64_tensor(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0], &[1, 2, 3], false);
        let g4_ac = id4.affine_grid(&[1, 1, 2, 3], true).unwrap();
        // W=3 => x=[-1, 0, 1], H=2 => y=[-1, 1]
        assert_close_f64(
            &g4_ac.to_f64_vec().unwrap(),
            &[
                -1.0, -1.0, 0.0, -1.0, 1.0, -1.0, // y=-1
                -1.0, 1.0, 0.0, 1.0, 1.0, 1.0, // y=+1
            ],
            1e-12,
            "affine_grid 4D identity align_corners=true",
        );

        let g4_noac = id4.affine_grid(&[1, 1, 2, 2], false).unwrap();
        // W=2, H=2, align_corners=false => [-0.5, 0.5]
        assert_close_f64(
            &g4_noac.to_f64_vec().unwrap(),
            &[-0.5, -0.5, 0.5, -0.5, -0.5, 0.5, 0.5, 0.5],
            1e-12,
            "affine_grid 4D identity align_corners=false",
        );

        // Unit spatial dimension H=1 => y=0.0
        let g4_unit = id4.affine_grid(&[1, 1, 1, 2], true).unwrap();
        assert_close_f64(
            &g4_unit.to_f64_vec().unwrap(),
            &[-1.0, 0.0, 1.0, 0.0],
            1e-12,
            "affine_grid 4D unit H=1",
        );

        // 5D affine_grid: [N=2, 3, 4], size=[2, 2, 3, 3, 4]
        let theta5_vals: Vec<f64> = (0..2 * 3 * 4)
            .map(|i| ((i as f64) * 0.37 - 0.5).sin() * 0.7)
            .collect();
        let theta5 = f64_tensor(&theta5_vals, &[2, 3, 4], true);
        for align_corners in [false, true] {
            let g5 = theta5.affine_grid(&[2, 2, 3, 3, 4], align_corners).unwrap();
            assert_eq!(g5.dims(), &[2, 3, 3, 4, 3]);
            gradcheck(
                |ins| ins[0].affine_grid(&[2, 2, 3, 3, 4], align_corners),
                &[&theta5],
                GradcheckConfig::default(),
            )
            .unwrap();
        }
    }

    // ---------------- Grid Sample 4D & 5D + F64 Gradcheck ----------------

    #[test]
    fn test_grid_sample_4d_5d_modes_padding_and_gradcheck() {
        // Carefully selected grid coordinates staying strictly away from integer pixel centers,
        // border clips, and reflection fold boundaries for spatial sizes 3 and 4 under both
        // align_corners=false and align_corners=true (including out-of-bounds points -1.37, 1.43).
        let coords = [-1.37, -0.87, -0.51, -0.13, 0.11, 0.47, 0.83, 1.43];

        // 4D input [2, 2, 4, 4] and grid [2, 2, 3, 2]
        let inp4_vals: Vec<f64> = (0..2 * 2 * 4 * 4)
            .map(|i| ((i as f64) * 0.31 - 1.2).sin() * 1.5)
            .collect();
        let grid4_vals: Vec<f64> = (0..2 * 2 * 3 * 2)
            .map(|i| coords[(i * 3 + 1) % coords.len()])
            .collect();
        let inp4 = f64_tensor(&inp4_vals, &[2, 2, 4, 4], true);
        let grid4 = f64_tensor(&grid4_vals, &[2, 2, 3, 2], true);

        let pads = [
            GridSamplePaddingMode::Zeros,
            GridSamplePaddingMode::Border,
            GridSamplePaddingMode::Reflection,
        ];

        // 4D Bilinear & Bicubic across all padding modes and align_corners={false, true}
        for mode in [GridSampleMode::Bilinear, GridSampleMode::Bicubic] {
            for pad in pads {
                for ac in [false, true] {
                    let y = inp4.grid_sample(&grid4, mode, pad, ac).unwrap();
                    assert_eq!(y.dims(), &[2, 2, 2, 3]);
                    gradcheck(
                        |ins| ins[0].grid_sample(&ins[1], mode, pad, ac),
                        &[&inp4, &grid4],
                        GradcheckConfig::default(),
                    )
                    .unwrap();
                }
            }
        }

        // 4D Nearest: gradcheck wrt input, and verify grad_grid is exact zero
        for pad in pads {
            let y_nn = inp4
                .grid_sample(&grid4, GridSampleMode::Nearest, pad, false)
                .unwrap();
            let go = f64_tensor(
                &(0..y_nn.numel())
                    .map(|i| (i as f64) * 0.13 - 0.5)
                    .collect::<Vec<_>>(),
                y_nn.dims(),
                false,
            );
            let grads = grad(&[&y_nn], &[&inp4, &grid4], Some(&[go]), false, false).unwrap();
            let gg = grads[1].as_ref().unwrap().to_f64_vec().unwrap();
            assert_close_f64(
                &gg,
                &vec![0.0; gg.len()],
                1e-12,
                "4D nearest grad_grid == 0",
            );

            let grid4_frozen = f64_tensor(&grid4_vals, &[2, 2, 3, 2], false);
            gradcheck(
                |ins| ins[0].grid_sample(&grid4_frozen, GridSampleMode::Nearest, pad, false),
                &[&inp4],
                GradcheckConfig::default(),
            )
            .unwrap();
        }

        // 5D Bilinear across all padding modes and align_corners={false, true}
        let inp5_vals: Vec<f64> = (0..2 * 2 * 3 * 3 * 4)
            .map(|i| ((i as f64) * 0.27 + 0.3).cos() * 1.3)
            .collect();
        let grid5_vals: Vec<f64> = (0..2 * 2 * 2 * 2 * 3)
            .map(|i| coords[(i * 5 + 2) % coords.len()])
            .collect();
        let inp5 = f64_tensor(&inp5_vals, &[2, 2, 3, 3, 4], true);
        let grid5 = f64_tensor(&grid5_vals, &[2, 2, 2, 2, 3], true);

        for pad in pads {
            for ac in [false, true] {
                let y5 = inp5
                    .grid_sample(&grid5, GridSampleMode::Bilinear, pad, ac)
                    .unwrap();
                assert_eq!(y5.dims(), &[2, 2, 2, 2, 2]);
                gradcheck(
                    |ins| ins[0].grid_sample(&ins[1], GridSampleMode::Bilinear, pad, ac),
                    &[&inp5, &grid5],
                    GradcheckConfig::default(),
                )
                .unwrap();
            }
        }

        // Partial requires_grad: input-only and grid-only
        let inp4_frozen = f64_tensor(&inp4_vals, &[2, 2, 4, 4], false);
        let grid4_frozen = f64_tensor(&grid4_vals, &[2, 2, 3, 2], false);
        gradcheck(
            |ins| {
                ins[0].grid_sample(
                    &grid4_frozen,
                    GridSampleMode::Bilinear,
                    GridSamplePaddingMode::Zeros,
                    false,
                )
            },
            &[&inp4],
            GradcheckConfig::default(),
        )
        .unwrap();
        gradcheck(
            |ins| {
                inp4_frozen.grid_sample(
                    &ins[0],
                    GridSampleMode::Bicubic,
                    GridSamplePaddingMode::Reflection,
                    true,
                )
            },
            &[&grid4],
            GradcheckConfig::default(),
        )
        .unwrap();

        // End-to-end STN chain: theta -> affine_grid -> grid_sample (4D)
        let theta4 = f64_tensor(
            &[
                0.73, -0.11, 0.07, 0.13, 0.69, -0.05, 0.81, 0.09, -0.06, -0.14, 0.77, 0.08,
            ],
            &[2, 2, 3],
            true,
        );
        gradcheck(
            |ins| {
                let g = ins[1].affine_grid(&[2, 2, 3, 3], false)?;
                ins[0].grid_sample(
                    &g,
                    GridSampleMode::Bilinear,
                    GridSamplePaddingMode::Border,
                    false,
                )
            },
            &[&inp4, &theta4],
            GradcheckConfig::default(),
        )
        .unwrap();
    }

    // ---------------- retain_graph=true & In-Place Version Check ----------------

    #[test]
    fn test_retain_graph_and_inplace_version_check() {
        let inp = f64_tensor(
            &(0..18).map(|i| (i as f64) * 0.2 - 0.7).collect::<Vec<_>>(),
            &[1, 2, 3, 3],
            true,
        );
        let grid = f64_tensor(
            &[-0.51, 0.11, 0.47, -0.13, 0.83, -0.51, -0.13, 0.47],
            &[1, 2, 2, 2],
            true,
        );
        let out = inp
            .grid_sample(
                &grid,
                GridSampleMode::Bilinear,
                GridSamplePaddingMode::Zeros,
                false,
            )
            .unwrap();
        let go = f64_tensor(
            &[0.3, -0.4, 0.5, -0.2, 0.7, 0.1, -0.6, 0.8],
            out.dims(),
            false,
        );

        // First backward with retain_graph=true must keep saved tensors intact.
        let g1 = grad(
            &[&out],
            &[&inp, &grid],
            Some(std::slice::from_ref(&go)),
            true,
            false,
        )
        .unwrap();
        // Second backward with retain_graph=false must produce identical gradients and release state.
        let g2 = grad(
            &[&out],
            &[&inp, &grid],
            Some(std::slice::from_ref(&go)),
            false,
            false,
        )
        .unwrap();
        assert_close_f64(
            &g1[0].as_ref().unwrap().to_f64_vec().unwrap(),
            &g2[0].as_ref().unwrap().to_f64_vec().unwrap(),
            1e-12,
            "grid_sample retain_graph gi",
        );
        assert_close_f64(
            &g1[1].as_ref().unwrap().to_f64_vec().unwrap(),
            &g2[1].as_ref().unwrap().to_f64_vec().unwrap(),
            1e-12,
            "grid_sample retain_graph gg",
        );
        // Third backward after release must fail.
        assert!(grad(&[&out], &[&inp, &grid], Some(&[go]), false, false).is_err());

        // retain_graph=true on affine_grid
        let theta = f64_tensor(&[0.9, -0.1, 0.05, 0.1, 0.8, -0.05], &[1, 2, 3], true);
        let ag = theta.affine_grid(&[1, 1, 2, 2], false).unwrap();
        let ago = f64_tensor(
            &[0.1, -0.2, 0.3, 0.4, -0.5, 0.6, 0.7, -0.8],
            ag.dims(),
            false,
        );
        let ag1 = grad(
            &[&ag],
            &[&theta],
            Some(std::slice::from_ref(&ago)),
            true,
            false,
        )
        .unwrap();
        let ag2 = grad(&[&ag], &[&theta], Some(&[ago]), false, false).unwrap();
        assert_close_f64(
            &ag1[0].as_ref().unwrap().to_f64_vec().unwrap(),
            &ag2[0].as_ref().unwrap().to_f64_vec().unwrap(),
            1e-12,
            "affine_grid retain_graph",
        );

        // retain_graph=true on int4_linear, nf4_linear, and fake_quantize_*
        let w_vals: Vec<f32> = (0..2 * 4).map(|i| (i as f32) * 0.25 - 0.8).collect();
        let (wp_i4, sc_i4) = pack_int4_symmetric(&w_vals, 2, 4, 4, Device::Cpu);
        let x_lin = f64_tensor(&[0.2, -0.4, 0.6, -0.1, 0.5, 0.3, -0.7, 0.2], &[2, 4], true);
        let b_lin = f64_tensor(&[0.1, -0.2], &[2], true);
        let y_i4 = x_lin
            .int4_linear(&wp_i4, &sc_i4, None, Some(&b_lin), 2, 4, 4)
            .unwrap();
        let go_lin = f64_tensor(&[0.5, -0.3, 0.2, 0.7], &[2, 2], false);
        let i4_g1 = grad(
            &[&y_i4],
            &[&x_lin, &b_lin],
            Some(std::slice::from_ref(&go_lin)),
            true,
            false,
        )
        .unwrap();
        let i4_g2 = grad(
            &[&y_i4],
            &[&x_lin, &b_lin],
            Some(std::slice::from_ref(&go_lin)),
            false,
            false,
        )
        .unwrap();
        assert_close_f64(
            &i4_g1[0].as_ref().unwrap().to_f64_vec().unwrap(),
            &i4_g2[0].as_ref().unwrap().to_f64_vec().unwrap(),
            1e-12,
            "int4_linear retain_graph gx",
        );
        assert_close_f64(
            &i4_g1[1].as_ref().unwrap().to_f64_vec().unwrap(),
            &i4_g2[1].as_ref().unwrap().to_f64_vec().unwrap(),
            1e-12,
            "int4_linear retain_graph gb",
        );

        let (wp_nf4, am_nf4, _) = pack_nf4(&w_vals, 2, 4, 4, false, 4, Device::Cpu);
        let y_nf4 = x_lin
            .nf4_linear(&wp_nf4, &am_nf4, None, Some(&b_lin), 2, 4, 4, 4)
            .unwrap();
        let nf4_g1 = grad(
            &[&y_nf4],
            &[&x_lin, &b_lin],
            Some(std::slice::from_ref(&go_lin)),
            true,
            false,
        )
        .unwrap();
        let nf4_g2 = grad(&[&y_nf4], &[&x_lin, &b_lin], Some(&[go_lin]), false, false).unwrap();
        assert_close_f64(
            &nf4_g1[0].as_ref().unwrap().to_f64_vec().unwrap(),
            &nf4_g2[0].as_ref().unwrap().to_f64_vec().unwrap(),
            1e-12,
            "nf4_linear retain_graph gx",
        );

        let y_fq = x_lin
            .fake_quantize_per_tensor_affine(0.25, 0, -4, 4)
            .unwrap();
        let go_fq = f64_tensor(
            &[0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8],
            &[2, 4],
            false,
        );
        let fq_g1 = grad(
            &[&y_fq],
            &[&x_lin],
            Some(std::slice::from_ref(&go_fq)),
            true,
            false,
        )
        .unwrap();
        let fq_g2 = grad(&[&y_fq], &[&x_lin], Some(&[go_fq]), false, false).unwrap();
        assert_close_f64(
            &fq_g1[0].as_ref().unwrap().to_f64_vec().unwrap(),
            &fq_g2[0].as_ref().unwrap().to_f64_vec().unwrap(),
            1e-12,
            "fake_quant retain_graph gx",
        );

        // In-place storage mutation of saved input triggers VersionMismatch on backward.
        let inp_mut = f64_tensor(&[0.1; 18], &[1, 2, 3, 3], true);
        let out_mut = inp_mut
            .grid_sample(
                &grid,
                GridSampleMode::Bilinear,
                GridSamplePaddingMode::Zeros,
                false,
            )
            .unwrap();
        no_grad(|| inp_mut.detach().fill_(0.0)).unwrap();
        let err = grad(
            &[&out_mut],
            &[&inp_mut, &grid],
            Some(&[f64_tensor(&[1.0; 8], &[1, 2, 2, 2], false)]),
            false,
            false,
        );
        assert!(matches!(err, Err(FireError::VersionMismatch(_))));
    }

    // ---------------- Error Contracts & Device::Meta Dry-Run ----------------

    #[test]
    fn test_error_contracts_and_meta_dry_run() {
        let x2 = f32_tensor(&[1.0; 8], &[2, 4], Device::Cpu, false);
        let wp = u8_tensor(&[0u8; 4], &[2, 2], Device::Cpu);
        let sc = f32_tensor(&[1.0; 2], &[2, 1], Device::Cpu, false);

        // INT4 invalid group_size / dtype / shape
        assert!(matches!(
            wp.int4_dequant(&sc, None, 2, 4, 0, DType::F32),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            wp.int4_dequant(&sc, None, 2, 4, 3, DType::F32),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            wp.int4_dequant(&sc, None, 2, 4, 4, DType::I32),
            Err(FireError::DTypeMismatch(_))
        ));
        assert!(matches!(
            x2.int4_linear(&wp, &sc, None, None, 2, 6, 2),
            Err(FireError::ShapeMismatch(_))
        ));
        let bad_bias = f32_tensor(&[0.0; 3], &[3], Device::Cpu, false);
        assert!(matches!(
            x2.int4_linear(&wp, &sc, None, Some(&bad_bias), 2, 4, 4),
            Err(FireError::ShapeMismatch(_))
        ));

        // NF4 invalid block_size / dq_block_size
        let am = f32_tensor(&[1.0; 2], &[2], Device::Cpu, false);
        assert!(matches!(
            wp.nf4_dequant(&am, None, 2, 4, 0, 4, DType::F32),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            wp.nf4_dequant(&am, None, 2, 4, 3, 4, DType::F32),
            Err(FireError::InvalidArgument(_))
        ));
        let dq = f32_tensor(&[1.0], &[1], Device::Cpu, false);
        let am_u8 = u8_tensor(&[10u8; 2], &[2], Device::Cpu);
        assert!(matches!(
            wp.nf4_dequant(&am_u8, Some(&dq), 2, 4, 4, 0, DType::F32),
            Err(FireError::InvalidArgument(_))
        ));

        // FakeQuantize per-tensor & per-channel contracts
        assert!(matches!(
            x2.fake_quantize_per_tensor_affine(0.0, 0, -128, 127),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            x2.fake_quantize_per_tensor_affine(-0.5, 0, -128, 127),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            x2.fake_quantize_per_tensor_affine(f64::NAN, 0, -128, 127),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            x2.fake_quantize_per_tensor_affine(0.5, 0, 10, 5),
            Err(FireError::InvalidArgument(_))
        ));
        let ch_sc = f32_tensor(&[0.5; 4], &[4], Device::Cpu, false);
        let ch_zp = i32_tensor(&[0; 4], &[4], Device::Cpu);
        let bad_ch_sc = f32_tensor(&[0.5; 3], &[3], Device::Cpu, false);
        assert!(matches!(
            x2.fake_quantize_per_channel_affine(&ch_sc, &ch_zp, 2, -128, 127),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            x2.fake_quantize_per_channel_affine(&ch_sc, &ch_zp, -3, -128, 127),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            x2.fake_quantize_per_channel_affine(&bad_ch_sc, &ch_zp, -1, -128, 127),
            Err(FireError::ShapeMismatch(_))
        ));
        assert!(matches!(
            x2.fake_quantize_per_channel_affine(&ch_sc, &ch_zp, -1, 10, 5),
            Err(FireError::InvalidArgument(_))
        ));

        // affine_grid contracts
        let theta4 = f32_tensor(&[0.0; 6], &[1, 2, 3], Device::Cpu, false);
        assert!(matches!(
            theta4.affine_grid(&[1, 3, 4], false),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            theta4.affine_grid(&[1, 3, 0, 4], false),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            theta4.affine_grid(&[2, 3, 4, 4], false),
            Err(FireError::ShapeMismatch(_))
        ));
        assert!(matches!(
            theta4.affine_grid(&[1, 3, 2, 4, 4], false),
            Err(FireError::ShapeMismatch(_))
        ));

        // grid_sample contracts (including Bicubic on 5D -> InvalidArgument)
        let inp5 = f32_tensor(&[0.0; 16], &[1, 2, 2, 2, 2], Device::Cpu, false);
        let grid5 = f32_tensor(&[0.0; 24], &[1, 2, 2, 2, 3], Device::Cpu, false);
        assert!(matches!(
            inp5.grid_sample(
                &grid5,
                GridSampleMode::Bicubic,
                GridSamplePaddingMode::Zeros,
                false
            ),
            Err(FireError::InvalidArgument(_))
        ));
        let bad_grid5 = f32_tensor(&[0.0; 16], &[1, 2, 2, 2, 2], Device::Cpu, false);
        assert!(matches!(
            inp5.grid_sample(
                &bad_grid5,
                GridSampleMode::Bilinear,
                GridSamplePaddingMode::Zeros,
                false
            ),
            Err(FireError::ShapeMismatch(_))
        ));
        assert!(matches!(
            x2.grid_sample(
                &x2,
                GridSampleMode::Bilinear,
                GridSamplePaddingMode::Zeros,
                false
            ),
            Err(FireError::InvalidArgument(_))
        ));

        // Device::Meta dry-run (shape & dtype propagation + backward)
        let mx = Tensor::zeros(&[2, 4], DType::F32, Device::Meta)
            .unwrap()
            .with_requires_grad(true);
        let mwp = Tensor::zeros(&[3, 2], DType::U8, Device::Meta).unwrap();
        let msc = Tensor::zeros(&[3, 1], DType::F32, Device::Meta).unwrap();
        let mb = Tensor::zeros(&[3], DType::F32, Device::Meta)
            .unwrap()
            .with_requires_grad(true);
        let my_i4 = mx
            .int4_linear(&mwp, &msc, None, Some(&mb), 3, 4, 4)
            .unwrap();
        assert_eq!(my_i4.dims(), &[2, 3]);
        assert_eq!(my_i4.device(), Device::Meta);
        let my_i4_g = grad(
            &[&my_i4],
            &[&mx, &mb],
            Some(&[Tensor::zeros(&[2, 3], DType::F32, Device::Meta).unwrap()]),
            false,
            false,
        )
        .unwrap();
        assert_eq!(my_i4_g[0].as_ref().unwrap().dims(), &[2, 4]);
        assert_eq!(my_i4_g[1].as_ref().unwrap().dims(), &[3]);

        let mam = Tensor::zeros(&[3], DType::F32, Device::Meta).unwrap();
        let mwp_nf4 = Tensor::zeros(&[6], DType::U8, Device::Meta).unwrap();
        let my_nf4 = mx
            .nf4_linear(&mwp_nf4, &mam, None, Some(&mb), 3, 4, 4, 4)
            .unwrap();
        assert_eq!(my_nf4.dims(), &[2, 3]);

        let mfq = mx
            .fake_quantize_per_tensor_affine(0.1, 0, -128, 127)
            .unwrap();
        assert_eq!(mfq.dims(), &[2, 4]);
        let mch_sc = Tensor::zeros(&[4], DType::F32, Device::Meta).unwrap();
        let mch_zp = Tensor::zeros(&[4], DType::I32, Device::Meta).unwrap();
        let mfqc = mx
            .fake_quantize_per_channel_affine(&mch_sc, &mch_zp, -1, -128, 127)
            .unwrap();
        assert_eq!(mfqc.dims(), &[2, 4]);

        let mtheta = Tensor::zeros(&[2, 2, 3], DType::F32, Device::Meta)
            .unwrap()
            .with_requires_grad(true);
        let mag = mtheta.affine_grid(&[2, 3, 4, 5], false).unwrap();
        assert_eq!(mag.dims(), &[2, 4, 5, 2]);
        let minp = Tensor::zeros(&[2, 3, 4, 5], DType::F32, Device::Meta)
            .unwrap()
            .with_requires_grad(true);
        let mgs = minp
            .grid_sample(
                &mag,
                GridSampleMode::Bilinear,
                GridSamplePaddingMode::Zeros,
                false,
            )
            .unwrap();
        assert_eq!(mgs.dims(), &[2, 3, 4, 5]);
    }

    // ---------------- Live OpenCL iGPU Zero-Fallback Parity ----------------

    #[test]
    fn test_live_igpu_quant_grid_ops_zero_fallback_parity() {
        if !fire_backend::igpu_is_available() {
            return;
        }

        // 1) INT4 dequant & linear (symmetric & asymmetric, with trainable x & bias)
        {
            let (out_f, in_f, group_size) = (4usize, 8usize, 4usize);
            let w_vals: Vec<f32> = (0..out_f * in_f)
                .map(|i| ((i as f32) * 0.37 - 2.0).sin() * 1.6)
                .collect();
            let x_vals: Vec<f32> = (0..2 * 3 * in_f)
                .map(|i| ((i as f32) * 0.23 - 1.1).cos() * 0.8)
                .collect();
            let b_vals = [0.1f32, -0.25, 0.35, -0.05];

            let (cwp, csc, czp) =
                pack_int4_asymmetric(&w_vals, out_f, in_f, group_size, Device::Cpu);
            let cx = f32_tensor(&x_vals, &[2, 3, in_f], Device::Cpu, true);
            let cb = f32_tensor(&b_vals, &[out_f], Device::Cpu, true);
            let cw_hat = cwp
                .int4_dequant(&csc, Some(&czp), out_f, in_f, group_size, DType::F32)
                .unwrap();
            let cy = cx
                .int4_linear(&cwp, &csc, Some(&czp), Some(&cb), out_f, in_f, group_size)
                .unwrap();
            weighted_backward(&cy);

            let (gwp, gsc, gzp) =
                pack_int4_asymmetric(&w_vals, out_f, in_f, group_size, Device::Igpu);
            let gx = f32_tensor(&x_vals, &[2, 3, in_f], Device::Igpu, true);
            let gb = f32_tensor(&b_vals, &[out_f], Device::Igpu, true);
            let before = fire_backend::execution_stats();
            let gw_hat = gwp
                .int4_dequant(&gsc, Some(&gzp), out_f, in_f, group_size, DType::F32)
                .unwrap();
            let gy = gx
                .int4_linear(&gwp, &gsc, Some(&gzp), Some(&gb), out_f, in_f, group_size)
                .unwrap();
            weighted_backward(&gy);
            let after = fire_backend::execution_stats();

            assert_eq!(
                after.cpu_fallback_ops - before.cpu_fallback_ops,
                0,
                "int4_dequant/int4_linear iGPU fallback"
            );
            assert!(after.igpu_ops > before.igpu_ops);
            assert_close_f32(
                &gw_hat.to_f32_vec().unwrap(),
                &cw_hat.to_f32_vec().unwrap(),
                1e-4,
                "int4_dequant igpu",
            );
            assert_close_f32(
                &gy.to_f32_vec().unwrap(),
                &cy.to_f32_vec().unwrap(),
                1e-4,
                "int4_linear fwd igpu",
            );
            assert_close_f32(
                &gx.grad().unwrap().to_f32_vec().unwrap(),
                &cx.grad().unwrap().to_f32_vec().unwrap(),
                1e-4,
                "int4_linear gx igpu",
            );
            assert_close_f32(
                &gb.grad().unwrap().to_f32_vec().unwrap(),
                &cb.grad().unwrap().to_f32_vec().unwrap(),
                1e-4,
                "int4_linear gb igpu",
            );
        }

        // 2) NF4 dequant & linear (double quant, trainable x & bias)
        {
            let (out_f, in_f, block_size, dq_bs) = (4usize, 8usize, 4usize, 4usize);
            let w_vals: Vec<f32> = (0..out_f * in_f)
                .map(|i| ((i as f32) * 0.43 + 0.5).cos() * 1.4)
                .collect();
            let x_vals: Vec<f32> = (0..3 * in_f)
                .map(|i| ((i as f32) * 0.19 - 0.7).sin() * 0.9)
                .collect();
            let b_vals = [-0.2f32, 0.3, -0.1, 0.4];

            let (cwp, cam, cdq) =
                pack_nf4(&w_vals, out_f, in_f, block_size, true, dq_bs, Device::Cpu);
            let cx = f32_tensor(&x_vals, &[3, in_f], Device::Cpu, true);
            let cb = f32_tensor(&b_vals, &[out_f], Device::Cpu, true);
            let cw_hat = cwp
                .nf4_dequant(
                    &cam,
                    cdq.as_ref(),
                    out_f,
                    in_f,
                    block_size,
                    dq_bs,
                    DType::F32,
                )
                .unwrap();
            let cy = cx
                .nf4_linear(
                    &cwp,
                    &cam,
                    cdq.as_ref(),
                    Some(&cb),
                    out_f,
                    in_f,
                    block_size,
                    dq_bs,
                )
                .unwrap();
            weighted_backward(&cy);

            let (gwp, gam, gdq) =
                pack_nf4(&w_vals, out_f, in_f, block_size, true, dq_bs, Device::Igpu);
            let gx = f32_tensor(&x_vals, &[3, in_f], Device::Igpu, true);
            let gb = f32_tensor(&b_vals, &[out_f], Device::Igpu, true);
            let before = fire_backend::execution_stats();
            let gw_hat = gwp
                .nf4_dequant(
                    &gam,
                    gdq.as_ref(),
                    out_f,
                    in_f,
                    block_size,
                    dq_bs,
                    DType::F32,
                )
                .unwrap();
            let gy = gx
                .nf4_linear(
                    &gwp,
                    &gam,
                    gdq.as_ref(),
                    Some(&gb),
                    out_f,
                    in_f,
                    block_size,
                    dq_bs,
                )
                .unwrap();
            weighted_backward(&gy);
            let after = fire_backend::execution_stats();

            assert_eq!(
                after.cpu_fallback_ops - before.cpu_fallback_ops,
                0,
                "nf4_dequant/nf4_linear iGPU fallback"
            );
            assert!(after.igpu_ops > before.igpu_ops);
            assert_close_f32(
                &gw_hat.to_f32_vec().unwrap(),
                &cw_hat.to_f32_vec().unwrap(),
                1e-4,
                "nf4_dequant igpu",
            );
            assert_close_f32(
                &gy.to_f32_vec().unwrap(),
                &cy.to_f32_vec().unwrap(),
                1e-4,
                "nf4_linear fwd igpu",
            );
            assert_close_f32(
                &gx.grad().unwrap().to_f32_vec().unwrap(),
                &cx.grad().unwrap().to_f32_vec().unwrap(),
                1e-4,
                "nf4_linear gx igpu",
            );
            assert_close_f32(
                &gb.grad().unwrap().to_f32_vec().unwrap(),
                &cb.grad().unwrap().to_f32_vec().unwrap(),
                1e-4,
                "nf4_linear gb igpu",
            );
        }

        // 3) FakeQuantize per-tensor & per-channel STE on iGPU
        {
            let x_vals: Vec<f32> = (0..2 * 3 * 4).map(|i| (i as f32) * 0.27 - 3.1).collect();
            let sc_vals = [0.25f32, 0.5, 0.125];
            let zp_vals = [0i32, 3, -2];

            let cx1 = f32_tensor(&x_vals, &[2, 3, 4], Device::Cpu, true);
            let cy1 = cx1.fake_quantize_per_tensor_affine(0.2, 1, -8, 8).unwrap();
            weighted_backward(&cy1);

            let gx1 = f32_tensor(&x_vals, &[2, 3, 4], Device::Igpu, true);
            let before = fire_backend::execution_stats();
            let gy1 = gx1.fake_quantize_per_tensor_affine(0.2, 1, -8, 8).unwrap();
            weighted_backward(&gy1);
            let after = fire_backend::execution_stats();
            assert_eq!(
                after.cpu_fallback_ops - before.cpu_fallback_ops,
                0,
                "fake_quant_per_tensor iGPU fallback"
            );
            assert!(after.igpu_ops > before.igpu_ops);
            assert_close_f32(
                &gy1.to_f32_vec().unwrap(),
                &cy1.to_f32_vec().unwrap(),
                1e-5,
                "fq_per_tensor fwd igpu",
            );
            assert_close_f32(
                &gx1.grad().unwrap().to_f32_vec().unwrap(),
                &cx1.grad().unwrap().to_f32_vec().unwrap(),
                1e-5,
                "fq_per_tensor gx igpu",
            );

            let cx2 = f32_tensor(&x_vals, &[2, 3, 4], Device::Cpu, true);
            let csc = f32_tensor(&sc_vals, &[3], Device::Cpu, false);
            let czp = i32_tensor(&zp_vals, &[3], Device::Cpu);
            let cy2 = cx2
                .fake_quantize_per_channel_affine(&csc, &czp, -2, -10, 10)
                .unwrap();
            weighted_backward(&cy2);

            let gx2 = f32_tensor(&x_vals, &[2, 3, 4], Device::Igpu, true);
            let gsc = f32_tensor(&sc_vals, &[3], Device::Igpu, false);
            let gzp = i32_tensor(&zp_vals, &[3], Device::Igpu);
            let before = fire_backend::execution_stats();
            let gy2 = gx2
                .fake_quantize_per_channel_affine(&gsc, &gzp, -2, -10, 10)
                .unwrap();
            weighted_backward(&gy2);
            let after = fire_backend::execution_stats();
            assert_eq!(
                after.cpu_fallback_ops - before.cpu_fallback_ops,
                0,
                "fake_quant_per_channel iGPU fallback"
            );
            assert!(after.igpu_ops > before.igpu_ops);
            assert_close_f32(
                &gy2.to_f32_vec().unwrap(),
                &cy2.to_f32_vec().unwrap(),
                1e-5,
                "fq_per_channel fwd igpu",
            );
            assert_close_f32(
                &gx2.grad().unwrap().to_f32_vec().unwrap(),
                &cx2.grad().unwrap().to_f32_vec().unwrap(),
                1e-5,
                "fq_per_channel gx igpu",
            );
        }

        // 4) 4D & 5D affine_grid + grid_sample (Bilinear, Bicubic, Nearest across padding modes)
        {
            let t4_vals = [0.85f32, -0.12, 0.08, 0.14, 0.9, -0.06];
            let inp4_vals: Vec<f32> = (0..32).map(|i| ((i as f32) * 0.31 - 1.1).sin()).collect();

            for (mode, pad, ac) in [
                (
                    GridSampleMode::Bilinear,
                    GridSamplePaddingMode::Zeros,
                    false,
                ),
                (
                    GridSampleMode::Bicubic,
                    GridSamplePaddingMode::Reflection,
                    true,
                ),
                (
                    GridSampleMode::Nearest,
                    GridSamplePaddingMode::Border,
                    false,
                ),
            ] {
                let ctheta = f32_tensor(&t4_vals, &[1, 2, 3], Device::Cpu, true);
                let cinp = f32_tensor(&inp4_vals, &[1, 2, 4, 4], Device::Cpu, true);
                let cg = ctheta.affine_grid(&[1, 2, 3, 4], ac).unwrap();
                let cy = cinp.grid_sample(&cg, mode, pad, ac).unwrap();
                weighted_backward(&cy);

                let gtheta = f32_tensor(&t4_vals, &[1, 2, 3], Device::Igpu, true);
                let ginp = f32_tensor(&inp4_vals, &[1, 2, 4, 4], Device::Igpu, true);
                let before = fire_backend::execution_stats();
                let gg = gtheta.affine_grid(&[1, 2, 3, 4], ac).unwrap();
                let gy = ginp.grid_sample(&gg, mode, pad, ac).unwrap();
                weighted_backward(&gy);
                let after = fire_backend::execution_stats();

                assert_eq!(
                    after.cpu_fallback_ops - before.cpu_fallback_ops,
                    0,
                    "4D affine_grid/grid_sample iGPU fallback ({mode:?}, {pad:?})"
                );
                assert!(after.igpu_ops > before.igpu_ops);
                assert_close_f32(
                    &gy.to_f32_vec().unwrap(),
                    &cy.to_f32_vec().unwrap(),
                    1e-4,
                    "4D stn fwd igpu",
                );
                assert_close_f32(
                    &ginp.grad().unwrap().to_f32_vec().unwrap(),
                    &cinp.grad().unwrap().to_f32_vec().unwrap(),
                    1e-4,
                    "4D stn grad_input igpu",
                );
                assert_close_f32(
                    &gtheta.grad().unwrap().to_f32_vec().unwrap(),
                    &ctheta.grad().unwrap().to_f32_vec().unwrap(),
                    1e-4,
                    "4D stn grad_theta igpu",
                );
            }

            // 5D affine_grid + 5D Bilinear grid_sample on iGPU
            let t5_vals = [
                0.8f32, -0.1, 0.05, 0.07, 0.09, 0.85, -0.04, -0.05, -0.06, 0.08, 0.9, 0.03,
            ];
            let inp5_vals: Vec<f32> = (0..72).map(|i| ((i as f32) * 0.27 + 0.2).cos()).collect();
            let ct5 = f32_tensor(&t5_vals, &[1, 3, 4], Device::Cpu, true);
            let ci5 = f32_tensor(&inp5_vals, &[1, 2, 3, 3, 4], Device::Cpu, true);
            let cg5 = ct5.affine_grid(&[1, 2, 2, 3, 3], false).unwrap();
            let cy5 = ci5
                .grid_sample(
                    &cg5,
                    GridSampleMode::Bilinear,
                    GridSamplePaddingMode::Border,
                    false,
                )
                .unwrap();
            weighted_backward(&cy5);

            let gt5 = f32_tensor(&t5_vals, &[1, 3, 4], Device::Igpu, true);
            let gi5 = f32_tensor(&inp5_vals, &[1, 2, 3, 3, 4], Device::Igpu, true);
            let before = fire_backend::execution_stats();
            let gg5 = gt5.affine_grid(&[1, 2, 2, 3, 3], false).unwrap();
            let gy5 = gi5
                .grid_sample(
                    &gg5,
                    GridSampleMode::Bilinear,
                    GridSamplePaddingMode::Border,
                    false,
                )
                .unwrap();
            weighted_backward(&gy5);
            let after = fire_backend::execution_stats();

            assert_eq!(
                after.cpu_fallback_ops - before.cpu_fallback_ops,
                0,
                "5D affine_grid/grid_sample iGPU fallback"
            );
            assert!(after.igpu_ops > before.igpu_ops);
            assert_close_f32(
                &gy5.to_f32_vec().unwrap(),
                &cy5.to_f32_vec().unwrap(),
                1e-4,
                "5D stn fwd igpu",
            );
            assert_close_f32(
                &gi5.grad().unwrap().to_f32_vec().unwrap(),
                &ci5.grad().unwrap().to_f32_vec().unwrap(),
                1e-4,
                "5D stn grad_input igpu",
            );
            assert_close_f32(
                &gt5.grad().unwrap().to_f32_vec().unwrap(),
                &ct5.grad().unwrap().to_f32_vec().unwrap(),
                1e-4,
                "5D stn grad_theta igpu",
            );
        }
    }

    // ---------------- Wave 9 Remediation Unit Tests (M1, M2, Minors 1 & 5) ----------------

    #[test]
    fn test_m1_fake_quantize_per_channel_float_zp_rounding_order() {
        // Counterexample: x = [[0.4, 1.0]], scale = [1.0], zp = [0.4] (F32/F64), axis = 0, [0, 1]
        // Expected: q_unclamped = round(x / scale + zp) = [round(0.8), round(1.4)] = [1, 1]
        //   fwd = [[0.6, 0.6]], grad_x = [[1.0, 1.0]]
        for dtype in [DType::F32, DType::F64] {
            let x = if dtype == DType::F64 {
                f64_tensor(&[0.4, 1.0], &[1, 2], true)
            } else {
                f32_tensor(&[0.4, 1.0], &[1, 2], Device::Cpu, true)
            };
            let sc = if dtype == DType::F64 {
                f64_tensor(&[1.0], &[1], false)
            } else {
                f32_tensor(&[1.0], &[1], Device::Cpu, false)
            };
            let zp = if dtype == DType::F64 {
                f64_tensor(&[0.4], &[1], false)
            } else {
                f32_tensor(&[0.4], &[1], Device::Cpu, false)
            };
            let y = x
                .fake_quantize_per_channel_affine(&sc, &zp, 0, 0, 1)
                .unwrap();
            assert_close_f64(
                &y.to_f64_vec().unwrap(),
                &[0.6, 0.6],
                1e-6,
                "m1 float zp cpu fwd",
            );
            y.sum_dims(&[], false).unwrap().backward().unwrap();
            assert_close_f64(
                &x.grad().unwrap().to_f64_vec().unwrap(),
                &[1.0, 1.0],
                1e-6,
                "m1 float zp cpu bwd",
            );
        }

        if fire_backend::igpu_is_available() {
            let gx = f32_tensor(&[0.4, 1.0], &[1, 2], Device::Igpu, true);
            let gsc = f32_tensor(&[1.0], &[1], Device::Igpu, false);
            let gzp = f32_tensor(&[0.4], &[1], Device::Igpu, false);
            let before = fire_backend::execution_stats();
            let gy = gx
                .fake_quantize_per_channel_affine(&gsc, &gzp, 0, 0, 1)
                .unwrap();
            gy.sum_dims(&[], false).unwrap().backward().unwrap();
            let after = fire_backend::execution_stats();
            assert_eq!(
                after.cpu_fallback_ops - before.cpu_fallback_ops,
                0,
                "m1 float zp igpu fallback"
            );
            assert_close_f32(
                &gy.to_f32_vec().unwrap(),
                &[0.6, 0.6],
                1e-6,
                "m1 float zp igpu fwd",
            );
            assert_close_f32(
                &gx.grad().unwrap().to_f32_vec().unwrap(),
                &[1.0, 1.0],
                1e-6,
                "m1 float zp igpu bwd",
            );
        }
    }

    #[test]
    fn test_m2_fake_quantize_integer_zp_bounds_validation() {
        let mut devices = vec![Device::Cpu, Device::Meta];
        if fire_backend::igpu_is_available() {
            devices.push(Device::Igpu);
        }
        for dev in devices {
            let x = Tensor::zeros(&[2, 2], DType::F32, dev).unwrap();
            let before = fire_backend::execution_stats();
            assert!(matches!(
                x.fake_quantize_per_tensor_affine(0.5, -1, 0, 255),
                Err(FireError::InvalidArgument(_))
            ));
            assert!(matches!(
                x.fake_quantize_per_tensor_affine(0.5, 256, 0, 255),
                Err(FireError::InvalidArgument(_))
            ));
            assert!(x.fake_quantize_per_tensor_affine(0.5, 0, 0, 255).is_ok());
            assert!(x.fake_quantize_per_tensor_affine(0.5, 255, 0, 255).is_ok());
            if dev == Device::Igpu {
                let after = fire_backend::execution_stats();
                assert_eq!(after.cpu_fallback_ops - before.cpu_fallback_ops, 0);
            }
        }

        // Per-channel integer zero_point validation (CPU + live iGPU, including empty numel == 0)
        let mut pc_devices = vec![Device::Cpu];
        if fire_backend::igpu_is_available() {
            pc_devices.push(Device::Igpu);
        }
        for dev in pc_devices {
            let sc = f32_tensor(&[0.5, 0.5], &[2], dev, false);
            let bad_zp_low = i32_tensor(&[0, -1], &[2], dev);
            let bad_zp_high = i32_tensor(&[0, 2], &[2], dev);
            let bad_zp_i64 = Tensor::from_i64(&[0, 5], &[2], dev).unwrap();
            let float_zp_out = f32_tensor(&[0.0, 5.5], &[2], dev, false);

            for shape in [&[2usize, 2][..], &[0usize, 2][..]] {
                let x = Tensor::zeros(shape, DType::F32, dev).unwrap();
                let before = fire_backend::execution_stats();
                assert!(matches!(
                    x.fake_quantize_per_channel_affine(&sc, &bad_zp_low, 1, 0, 1),
                    Err(FireError::InvalidArgument(_))
                ));
                assert!(matches!(
                    x.fake_quantize_per_channel_affine(&sc, &bad_zp_high, 1, 0, 1),
                    Err(FireError::InvalidArgument(_))
                ));
                assert!(matches!(
                    x.fake_quantize_per_channel_affine(&sc, &bad_zp_i64, 1, 0, 1),
                    Err(FireError::InvalidArgument(_))
                ));
                // Floating-point zero_point remains exempt from [quant_min, quant_max] check
                assert!(x
                    .fake_quantize_per_channel_affine(&sc, &float_zp_out, 1, 0, 1)
                    .is_ok());
                if dev == Device::Igpu {
                    let after = fire_backend::execution_stats();
                    assert_eq!(
                        after.cpu_fallback_ops - before.cpu_fallback_ops,
                        0,
                        "m2 per-channel validation igpu fallback for shape {shape:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_minor1_and_minor5_affine_adjoint_grid_nan_and_f32_scale_dtype() {
        // Minor 5: scales/absmax/dq_scales must strictly be F32
        let wp = u8_tensor(&[0u8; 4], &[2, 2], Device::Cpu);
        let sc_f64 = f64_tensor(&[1.0, 1.0], &[2, 1], false);
        assert!(matches!(
            wp.int4_dequant(&sc_f64, None, 2, 4, 4, DType::F32),
            Err(FireError::DTypeMismatch(_))
        ));
        let am_f64 = f64_tensor(&[1.0, 1.0], &[2], false);
        assert!(matches!(
            wp.nf4_dequant(&am_f64, None, 2, 4, 4, 4, DType::F32),
            Err(FireError::DTypeMismatch(_))
        ));
        let am_u8 = u8_tensor(&[10u8; 2], &[2], Device::Cpu);
        let dq_f64 = f64_tensor(&[1.0], &[1], false);
        assert!(matches!(
            wp.nf4_dequant(&am_u8, Some(&dq_f64), 2, 4, 4, 4, DType::F32),
            Err(FireError::DTypeMismatch(_))
        ));

        // Minor 1: F32 affine_grid forward/backward exact adjoint + CPU vs iGPU parity
        let th_vals = [0.73f32, -0.21, 0.11, 0.19, 0.87, -0.09];
        let gg_vals: Vec<f32> = (0..7 * 9 * 2).map(|i| ((i as f32) * 0.37).sin()).collect();
        for ac in [false, true] {
            let th_c = f32_tensor(&th_vals, &[1, 2, 3], Device::Cpu, true);
            let g_c = th_c.affine_grid(&[1, 1, 7, 9], ac).unwrap();
            let go_c = f32_tensor(&gg_vals, &[1, 7, 9, 2], Device::Cpu, false);
            let gt_c = grad(
                &[&g_c],
                &[&th_c],
                Some(std::slice::from_ref(&go_c)),
                false,
                false,
            )
            .unwrap()[0]
                .clone()
                .unwrap();
            let lhs: f64 = g_c
                .to_f32_vec()
                .unwrap()
                .iter()
                .zip(&gg_vals)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            let rhs: f64 = th_vals
                .iter()
                .zip(gt_c.to_f32_vec().unwrap())
                .map(|(&a, b)| f64::from(a) * f64::from(b))
                .sum();
            assert!((lhs - rhs).abs() < 1e-4, "adjoint mismatch: {lhs} vs {rhs}");

            if fire_backend::igpu_is_available() {
                let th_g = f32_tensor(&th_vals, &[1, 2, 3], Device::Igpu, true);
                let go_g = f32_tensor(&gg_vals, &[1, 7, 9, 2], Device::Igpu, false);
                let g_g = th_g.affine_grid(&[1, 1, 7, 9], ac).unwrap();
                let gt_g = grad(&[&g_g], &[&th_g], Some(&[go_g]), false, false).unwrap()[0]
                    .clone()
                    .unwrap();
                assert_close_f32(
                    &gt_g.to_f32_vec().unwrap(),
                    &gt_c.to_f32_vec().unwrap(),
                    1e-5,
                    "minor1 affine_grid bwd cpu vs igpu",
                );
            }
        }

        // Minor 5: grid_sample Border clip with NaN / +/-Inf yields 0.0 grad_grid (no NaN)
        let mut gs_devs = vec![Device::Cpu];
        if fire_backend::igpu_is_available() {
            gs_devs.push(Device::Igpu);
        }
        for dev in gs_devs {
            let inp = f32_tensor(&[1.0, 2.0, 3.0, 4.0], &[1, 1, 2, 2], dev, false);
            let grd = f32_tensor(
                &[f32::NAN, 0.0, f32::INFINITY, f32::NEG_INFINITY],
                &[1, 1, 2, 2],
                dev,
                true,
            );
            let y = inp
                .grid_sample(
                    &grd,
                    GridSampleMode::Bilinear,
                    GridSamplePaddingMode::Border,
                    false,
                )
                .unwrap();
            let go = f32_tensor(&[1.0, 1.0], &[1, 1, 1, 2], dev, false);
            let gg = grad(&[&y], &[&grd], Some(&[go]), false, false).unwrap()[0]
                .clone()
                .unwrap()
                .to_f32_vec()
                .unwrap();
            assert_close_f32(&gg, &[0.0, 0.0, 0.0, 0.0], 1e-6, "minor5 border nan/inf gg");
        }
    }
}
