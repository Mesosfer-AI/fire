use std::sync::Arc;

pub use fire_backend::NF4_CODEBOOK;
use fire_types::{DType, FireError, FireResult};

use crate::autograd::{is_grad_enabled, GradNode, SavedSlot, SavedTensor};
use crate::ops::{validate_float_dtype, validate_same_device, validate_same_dtype};
use crate::tensor::Tensor;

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
}
