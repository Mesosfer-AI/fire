use std::sync::Arc;

use fire_types::{FireError, FireResult};

use super::metric_nll_losses::positive_pow;
use crate::autograd::{is_grad_enabled, no_grad, GradNode, SavedSlot};
use crate::ops::{
    scalar_const_f64_like, validate_float_dtype, validate_same_device, validate_same_dtype,
};
use crate::tensor::Tensor;

/// Autograd backward node for zero-sized `bilinear` fast paths (`batch == 0`, `out_features == 0`,
/// or `in1 == 0 || in2 == 0`).
struct BilinearEmptyBackward {
    state: SavedSlot<(Tensor, Tensor, Tensor, Option<Tensor>)>,
    sum_bias_grad: bool,
}

impl GradNode for BilinearEmptyBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(x1, x2, w, b)| {
                let mut ins = vec![x1.clone(), x2.clone(), w.clone()];
                if let Some(bias) = b {
                    ins.push(bias.clone());
                }
                ins
            })
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (x1, x2, w, bias) = self.state.get()?;
        let gx1 = if x1.requires_grad() {
            Some(Tensor::zeros(x1.dims(), x1.dtype(), x1.device())?)
        } else {
            None
        };
        let gx2 = if x2.requires_grad() {
            Some(Tensor::zeros(x2.dims(), x2.dtype(), x2.device())?)
        } else {
            None
        };
        let gw = if w.requires_grad() {
            Some(Tensor::zeros(w.dims(), w.dtype(), w.device())?)
        } else {
            None
        };
        let mut grads = vec![gx1, gx2, gw];
        if let Some(b) = bias {
            let gb = if b.requires_grad() {
                if self.sum_bias_grad {
                    let mut cur = grad_output.clone();
                    while cur.rank() > b.rank() {
                        cur = cur.sum_dim(0, false)?;
                    }
                    Some(cur)
                } else {
                    Some(Tensor::zeros(b.dims(), b.dtype(), b.device())?)
                }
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

impl Tensor {
    /// Functional 3D Batch Normalization over 5D `[N, C, D, H, W]` inputs matching
    /// `torch.nn.functional.batch_norm`.
    #[allow(clippy::too_many_arguments)]
    pub fn batch_norm3d(
        &self,
        running_mean: Option<&Tensor>,
        running_var: Option<&Tensor>,
        weight: Option<&Tensor>,
        bias: Option<&Tensor>,
        training: bool,
        momentum: f64,
        eps: f64,
    ) -> FireResult<Self> {
        if self.rank() != 5 {
            return Err(FireError::ShapeMismatch(format!(
                "batch_norm3d expects 5D [N, C, D, H, W] input, got {}",
                self.shape()
            )));
        }
        let dims = self.dims();
        let (n, c, d, h, w) = (dims[0], dims[1], dims[2], dims[3], dims[4]);
        let spatial = d
            .checked_mul(h)
            .and_then(|dh| dh.checked_mul(w))
            .ok_or_else(|| FireError::InvalidArgument("batch_norm3d: D * H * W overflow".into()))?;
        let flat = self.reshape(&[n, c, spatial])?;
        let out = crate::ops::spatial_ext::batch_norm1d(
            &flat,
            running_mean,
            running_var,
            weight,
            bias,
            training,
            momentum,
            eps,
        )?;
        out.reshape(dims)
    }

    /// Functional 3D Instance Normalization over 4D `[C, D, H, W]` or 5D `[N, C, D, H, W]` inputs
    /// matching `torch.nn.functional.instance_norm` / `torch.nn.InstanceNorm3d`.
    #[allow(clippy::too_many_arguments)]
    pub fn instance_norm3d(
        &self,
        running_mean: Option<&Tensor>,
        running_var: Option<&Tensor>,
        weight: Option<&Tensor>,
        bias: Option<&Tensor>,
        use_input_stats: bool,
        momentum: f64,
        eps: f64,
    ) -> FireResult<Self> {
        let dims = self.dims();
        let (n, c, d, h, w) = match self.rank() {
            4 => (1, dims[0], dims[1], dims[2], dims[3]),
            5 => (dims[0], dims[1], dims[2], dims[3], dims[4]),
            _ => {
                return Err(FireError::ShapeMismatch(format!(
                    "instance_norm3d expects 4D [C, D, H, W] or 5D [N, C, D, H, W] input, got {}",
                    self.shape()
                )));
            }
        };
        let spatial = d
            .checked_mul(h)
            .and_then(|dh| dh.checked_mul(w))
            .ok_or_else(|| {
                FireError::InvalidArgument("instance_norm3d: D * H * W overflow".into())
            })?;
        let flat = self.reshape(&[n, c, spatial])?;
        let out = crate::ops::spatial_ext::instance_norm(
            &flat,
            running_mean,
            running_var,
            weight,
            bias,
            use_input_stats,
            momentum,
            eps,
        )?;
        out.reshape(dims)
    }

    /// Local Response Normalization across channels (dim 1) for rank >= 3 `[N, C, ...]` inputs,
    /// matching `torch.nn.functional.local_response_norm`.
    pub fn local_response_norm(
        &self,
        size: usize,
        alpha: f64,
        beta: f64,
        k: f64,
    ) -> FireResult<Self> {
        validate_float_dtype("local_response_norm", self)?;
        if self.rank() < 3 {
            return Err(FireError::ShapeMismatch(format!(
                "local_response_norm expects input of rank >= 3, got {}",
                self.shape()
            )));
        }
        if size == 0 {
            return Err(FireError::InvalidArgument(
                "local_response_norm: size must be >= 1, got 0".into(),
            ));
        }
        if !alpha.is_finite() || !beta.is_finite() || !k.is_finite() {
            return Err(FireError::InvalidArgument(format!(
                "local_response_norm: alpha ({alpha}), beta ({beta}), and k ({k}) must be finite"
            )));
        }
        if self.numel() == 0 {
            return self.clone_tensor();
        }

        let dims = self.dims();
        let n = dims[0];
        let c = dims[1];
        let spatial: usize = dims[2..].iter().copied().product();
        let pad_left = (size / 2) as isize;
        let pad_right = ((size - 1) / 2) as isize;

        let sq = self.square()?.reshape(&[n, 1, c, spatial])?;
        let padded = if pad_left > 0 || pad_right > 0 {
            sq.pad(&[0, 0, pad_left, pad_right], 0.0)?
        } else {
            sq
        };
        let pooled = padded
            .avg_pool2d([size, 1], [1, 1], [0, 0], true)?
            .reshape(dims)?;
        let alpha_t = scalar_const_f64_like(alpha, &pooled)?;
        let k_t = scalar_const_f64_like(k, &pooled)?;
        let base = pooled.mul(&alpha_t)?.add(&k_t)?;
        let denom = positive_pow(&base, beta)?;
        self.div(&denom)
    }

    /// Channel shuffle across channel dim 1 for rank >= 3 `[N, C, ...]` inputs matching
    /// `torch.nn.functional.channel_shuffle`.
    pub fn channel_shuffle(&self, groups: usize) -> FireResult<Self> {
        if self.rank() < 3 {
            return Err(FireError::ShapeMismatch(format!(
                "channel_shuffle expects input with rank >= 3, got {}",
                self.shape()
            )));
        }
        if groups == 0 {
            return Err(FireError::InvalidArgument(
                "channel_shuffle: groups must be positive, got 0".into(),
            ));
        }
        let dims = self.dims();
        let n = dims[0];
        let c = dims[1];
        if !c.is_multiple_of(groups) {
            return Err(FireError::InvalidArgument(format!(
                "channel_shuffle: number of channels ({c}) must be divisible by groups ({groups})"
            )));
        }
        if self.numel() == 0 {
            return self.clone_tensor();
        }
        let channels_per_group = c / groups;
        let spatial: usize = dims[2..].iter().copied().product();
        self.reshape(&[n, groups, channels_per_group, spatial])?
            .transpose(1, 2)?
            .contiguous()?
            .reshape(dims)
    }

    /// Bilinear transformation `y[..., o] = sum_{i,j} x1[..., i] * W[o, i, j] * x2[..., j] + b[o]`
    /// matching `torch.nn.functional.bilinear` (`ATen/native/Linear.cpp`).
    pub fn bilinear(
        &self,
        input2: &Tensor,
        weight: &Tensor,
        bias: Option<&Tensor>,
    ) -> FireResult<Self> {
        validate_same_device("bilinear", self, input2)?;
        validate_same_device("bilinear", self, weight)?;
        if let Some(b) = bias {
            validate_same_device("bilinear", self, b)?;
        }
        validate_same_dtype("bilinear", self, input2)?;
        validate_same_dtype("bilinear", self, weight)?;
        if let Some(b) = bias {
            validate_same_dtype("bilinear", self, b)?;
        }
        validate_float_dtype("bilinear", self)?;

        if self.rank() == 0 || input2.rank() == 0 {
            return Err(FireError::ShapeMismatch(format!(
                "bilinear expects inputs of rank >= 1, got {} and {}",
                self.shape(),
                input2.shape()
            )));
        }
        if self.rank() != input2.rank() {
            return Err(FireError::ShapeMismatch(format!(
                "bilinear: input1 rank {} does not match input2 rank {}",
                self.rank(),
                input2.rank()
            )));
        }
        let batch_dims = &self.dims()[..self.rank() - 1];
        if batch_dims != &input2.dims()[..input2.rank() - 1] {
            return Err(FireError::ShapeMismatch(format!(
                "bilinear: input1 batch dims {batch_dims:?} do not match input2 batch dims {:?}",
                &input2.dims()[..input2.rank() - 1]
            )));
        }
        if weight.rank() != 3 {
            return Err(FireError::ShapeMismatch(format!(
                "bilinear: weight must be 3D [out_features, in1, in2], got {}",
                weight.shape()
            )));
        }
        let (out_features, w_in1, w_in2) = (weight.dims()[0], weight.dims()[1], weight.dims()[2]);
        let in1 = self.dims()[self.rank() - 1];
        let in2 = input2.dims()[input2.rank() - 1];
        if in1 != w_in1 || in2 != w_in2 {
            return Err(FireError::ShapeMismatch(format!(
                "bilinear: input feature dims ({in1}, {in2}) do not match weight {}",
                weight.shape()
            )));
        }
        if let Some(b) = bias {
            if b.rank() != 1 || b.dims()[0] != out_features {
                return Err(FireError::ShapeMismatch(format!(
                    "bilinear: bias shape {} must match [out_features={out_features}]",
                    b.shape()
                )));
            }
        }

        let batch_elems: usize = batch_dims.iter().copied().product();
        let mut out_dims = batch_dims.to_vec();
        out_dims.push(out_features);
        let any_req_grad = self.requires_grad()
            || input2.requires_grad()
            || weight.requires_grad()
            || bias.is_some_and(Tensor::requires_grad);
        if batch_elems == 0 || out_features == 0 {
            let out = Tensor::zeros(&out_dims, self.dtype(), self.device())?;
            if is_grad_enabled() && any_req_grad {
                return Ok(out.attach_grad_fn(Arc::new(BilinearEmptyBackward {
                    state: SavedSlot::new((
                        self.clone(),
                        input2.clone(),
                        weight.clone(),
                        bias.cloned(),
                    )),
                    sum_bias_grad: false,
                })));
            }
            return Ok(out);
        }
        if in1 == 0 || in2 == 0 {
            let out = no_grad(|| -> FireResult<Tensor> {
                let z = Tensor::zeros(&out_dims, self.dtype(), self.device())?;
                if let Some(b) = bias {
                    z.add(b)
                } else {
                    Ok(z)
                }
            })?;
            if is_grad_enabled() && any_req_grad {
                return Ok(out.attach_grad_fn(Arc::new(BilinearEmptyBackward {
                    state: SavedSlot::new((
                        self.clone(),
                        input2.clone(),
                        weight.clone(),
                        bias.cloned(),
                    )),
                    sum_bias_grad: true,
                })));
            }
            return Ok(out);
        }

        let out_in1 = out_features.checked_mul(in1).ok_or_else(|| {
            FireError::InvalidArgument("bilinear: out_features * in1 overflow".into())
        })?;
        let x1_2d = self.reshape(&[batch_elems, in1])?;
        let x2_2d = input2.reshape(&[batch_elems, in2])?;
        let w_2d = weight.reshape(&[out_in1, in2])?;
        let t1 =
            x2_2d
                .matmul(&w_2d.transpose(0, 1)?)?
                .reshape(&[batch_elems, out_features, in1])?;
        let mut out = t1
            .mul(&x1_2d.unsqueeze(1)?)?
            .sum_dim(-1, false)?
            .reshape(&out_dims)?;
        if let Some(b) = bias {
            out = out.add(b)?;
        }
        Ok(out)
    }
}
