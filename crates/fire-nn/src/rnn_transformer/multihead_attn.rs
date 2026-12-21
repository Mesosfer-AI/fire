//! Standard Multi-Head Attention (`MultiheadAttention`).

use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, FireResult, Generator};

use super::rnn_lstm_gru::affine_2d_or_1d;
use crate::init::xavier_uniform_;
use crate::linear::Linear;
use crate::mlp_drop::Dropout;
use crate::module::{convert_tensor, Module};

/// Standard Multi-Head Attention matching `torch.nn.MultiheadAttention`
/// (`in_proj_weight [3*E, E]`, optional `in_proj_bias [3*E]`, `out_proj: Linear`).
#[derive(Debug, Clone)]
pub struct MultiheadAttention {
    pub embed_dim: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub batch_first: bool,
    pub in_proj_weight: Tensor,
    pub in_proj_bias: Option<Tensor>,
    pub out_proj: Linear,
    dropout: Dropout,
    training: bool,
}

impl MultiheadAttention {
    /// Creates a `MultiheadAttention` module with Xavier-uniform projection weights matching PyTorch.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        embed_dim: usize,
        num_heads: usize,
        dropout: f32,
        bias: bool,
        batch_first: bool,
        seed: u64,
        device: Device,
    ) -> FireResult<Self> {
        if embed_dim == 0 || num_heads == 0 || !embed_dim.is_multiple_of(num_heads) {
            return Err(FireError::InvalidArgument(format!(
                "MultiheadAttention requires embed_dim ({embed_dim}) > 0 divisible by num_heads ({num_heads}) > 0"
            )));
        }
        let head_dim = embed_dim / num_heads;
        let mut rng = Generator::new(seed);
        let in_proj_weight = Tensor::zeros(&[3 * embed_dim, embed_dim], DType::F32, device)?
            .with_requires_grad(true);
        if device != Device::Meta {
            xavier_uniform_(&in_proj_weight, 1.0, &mut rng)?;
        }
        let in_proj_bias = if bias {
            Some(Tensor::zeros(&[3 * embed_dim], DType::F32, device)?.with_requires_grad(true))
        } else {
            None
        };
        let out_w =
            Tensor::zeros(&[embed_dim, embed_dim], DType::F32, device)?.with_requires_grad(true);
        if device != Device::Meta {
            xavier_uniform_(&out_w, 1.0, &mut rng)?;
        }
        let out_b = if bias {
            Some(Tensor::zeros(&[embed_dim], DType::F32, device)?.with_requires_grad(true))
        } else {
            None
        };
        let out_proj = Linear::from_tensors(out_w, out_b)?;
        let dropout_layer = Dropout::new(dropout, seed.wrapping_add(77))?;

        Ok(Self {
            embed_dim,
            num_heads,
            head_dim,
            batch_first,
            in_proj_weight,
            in_proj_bias,
            out_proj,
            dropout: dropout_layer,
            training: true,
        })
    }

    /// Constructs `MultiheadAttention` from explicit `in_proj_weight`, optional `in_proj_bias`, and `out_proj`.
    pub fn from_parts(
        in_proj_weight: Tensor,
        in_proj_bias: Option<Tensor>,
        out_proj: Linear,
        num_heads: usize,
        dropout: f32,
        batch_first: bool,
        seed: u64,
    ) -> FireResult<Self> {
        let embed_dim = out_proj.in_features();
        if num_heads == 0 || embed_dim == 0 || !embed_dim.is_multiple_of(num_heads) {
            return Err(FireError::InvalidArgument(format!(
                "MultiheadAttention embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads}) > 0"
            )));
        }
        if in_proj_weight.dims() != [3 * embed_dim, embed_dim] {
            return Err(FireError::ShapeMismatch(format!(
                "MultiheadAttention in_proj_weight expected [{}, {embed_dim}], got {}",
                3 * embed_dim,
                in_proj_weight.shape()
            )));
        }
        if let Some(ref b) = in_proj_bias {
            if b.dims() != [3 * embed_dim] {
                return Err(FireError::ShapeMismatch(format!(
                    "MultiheadAttention in_proj_bias expected [{}], got {}",
                    3 * embed_dim,
                    b.shape()
                )));
            }
        }
        Ok(Self {
            embed_dim,
            num_heads,
            head_dim: embed_dim / num_heads,
            batch_first,
            in_proj_weight,
            in_proj_bias,
            out_proj,
            dropout: Dropout::new(dropout, seed)?,
            training: true,
        })
    }

    /// Computes multi-head attention over `(query, key, value)` with optional `key_padding_mask`,
    /// `attn_mask` (Bool `true` = masked, or additive float), `need_weights`, and `is_causal`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_qkv(
        &self,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
        key_padding_mask: Option<&Tensor>,
        attn_mask: Option<&Tensor>,
        need_weights: bool,
        is_causal: bool,
    ) -> FireResult<(Tensor, Option<Tensor>)> {
        let unbatched = match (query.rank(), key.rank(), value.rank()) {
            (2, 2, 2) => true,
            (3, 3, 3) => false,
            _ => {
                return Err(FireError::ShapeMismatch(format!(
                    "MultiheadAttention expects all 2D or all 3D (q, k, v), got {}, {}, {}",
                    query.shape(),
                    key.shape(),
                    value.shape()
                )));
            }
        };

        let to_ble = |t: &Tensor| -> FireResult<Tensor> {
            if unbatched {
                t.unsqueeze(0)
            } else if self.batch_first {
                Ok(t.clone())
            } else {
                t.transpose(0, 1)?.contiguous()
            }
        };

        let q_ble = to_ble(query)?;
        let k_ble = to_ble(key)?;
        let v_ble = to_ble(value)?;

        let (b, l, eq) = (q_ble.dims()[0], q_ble.dims()[1], q_ble.dims()[2]);
        let (bk, s, ek) = (k_ble.dims()[0], k_ble.dims()[1], k_ble.dims()[2]);
        let (bv, sv, ev) = (v_ble.dims()[0], v_ble.dims()[1], v_ble.dims()[2]);
        if b != bk
            || b != bv
            || s != sv
            || eq != self.embed_dim
            || ek != self.embed_dim
            || ev != self.embed_dim
        {
            return Err(FireError::ShapeMismatch(format!(
                "MultiheadAttention incompatible shapes q={}, k={}, v={} for embed_dim={}",
                q_ble.shape(),
                k_ble.shape(),
                v_ble.shape(),
                self.embed_dim
            )));
        }

        let e = self.embed_dim;
        let h = self.num_heads;
        let d = self.head_dim;

        let w_q = self.in_proj_weight.narrow(0, 0, e)?;
        let w_k = self.in_proj_weight.narrow(0, e, e)?;
        let w_v = self.in_proj_weight.narrow(0, 2 * e, e)?;
        let (b_q, b_k, b_v) = match &self.in_proj_bias {
            Some(bias) => (
                Some(bias.narrow(0, 0, e)?),
                Some(bias.narrow(0, e, e)?),
                Some(bias.narrow(0, 2 * e, e)?),
            ),
            None => (None, None, None),
        };

        let q_proj = affine_2d_or_1d(&q_ble, &w_q, b_q.as_ref())?
            .reshape(&[b, l, h, d])?
            .transpose(1, 2)?;
        let k_proj = affine_2d_or_1d(&k_ble, &w_k, b_k.as_ref())?
            .reshape(&[b, s, h, d])?
            .transpose(1, 2)?;
        let v_proj = affine_2d_or_1d(&v_ble, &w_v, b_v.as_ref())?
            .reshape(&[b, s, h, d])?
            .transpose(1, 2)?;

        let scale = Tensor::full_with_dtype(
            &[1],
            1.0 / (d as f64).sqrt(),
            q_proj.dtype(),
            q_proj.device(),
        )?;
        let mut scores = q_proj.matmul(&k_proj.transpose(-2, -1)?)?.mul(&scale)?;

        if is_causal && l > 0 && s > 0 && scores.device() != Device::Meta {
            let mut mask_vals = Vec::with_capacity(l * s);
            for i in 0..l {
                for j in 0..s {
                    mask_vals.push(j > i);
                }
            }
            let causal = Tensor::from_bool(&mask_vals, &[1, 1, l, s], scores.device())?;
            scores = scores.masked_fill(&causal, f64::NEG_INFINITY)?;
        }

        if let Some(am) = attn_mask {
            let am_4d = match am.rank() {
                2 => {
                    if am.dims() != [l, s] {
                        return Err(FireError::ShapeMismatch(format!(
                            "MultiheadAttention 2D attn_mask expected [{l}, {s}], got {}",
                            am.shape()
                        )));
                    }
                    am.reshape(&[1, 1, l, s])?
                }
                3 => {
                    if am.dims() != [b * h, l, s] {
                        return Err(FireError::ShapeMismatch(format!(
                            "MultiheadAttention 3D attn_mask expected [{}, {l}, {s}], got {}",
                            b * h,
                            am.shape()
                        )));
                    }
                    am.reshape(&[b, h, l, s])?
                }
                4 => am.clone(),
                r => {
                    return Err(FireError::ShapeMismatch(format!(
                        "MultiheadAttention attn_mask must be 2D, 3D, or 4D, got rank {r}"
                    )));
                }
            };
            if am_4d.dtype() == DType::Bool {
                scores = scores.masked_fill(&am_4d, f64::NEG_INFINITY)?;
            } else if am_4d.dtype().is_floating_point() {
                let am_cast = if am_4d.dtype() == scores.dtype() {
                    am_4d
                } else {
                    am_4d.to_dtype(scores.dtype())?
                };
                scores = scores.add(&am_cast)?;
            } else {
                return Err(FireError::DTypeMismatch(format!(
                    "MultiheadAttention attn_mask must be Bool or float, got {}",
                    am_4d.dtype()
                )));
            }
        }

        if let Some(kpm) = key_padding_mask {
            let kpm_4d = if unbatched && kpm.rank() == 1 {
                if kpm.dims() != [s] {
                    return Err(FireError::ShapeMismatch(format!(
                        "MultiheadAttention unbatched key_padding_mask expected [{s}], got {}",
                        kpm.shape()
                    )));
                }
                kpm.reshape(&[1, 1, 1, s])?
            } else if kpm.rank() == 2 && kpm.dims() == [b, s] {
                kpm.reshape(&[b, 1, 1, s])?
            } else {
                return Err(FireError::ShapeMismatch(format!(
                    "MultiheadAttention key_padding_mask expected [{b}, {s}], got {}",
                    kpm.shape()
                )));
            };
            if kpm_4d.dtype() == DType::Bool {
                scores = scores.masked_fill(&kpm_4d, f64::NEG_INFINITY)?;
            } else if kpm_4d.dtype().is_floating_point() {
                let kpm_cast = if kpm_4d.dtype() == scores.dtype() {
                    kpm_4d
                } else {
                    kpm_4d.to_dtype(scores.dtype())?
                };
                scores = scores.add(&kpm_cast)?;
            } else {
                return Err(FireError::DTypeMismatch(format!(
                    "MultiheadAttention key_padding_mask must be Bool or float, got {}",
                    kpm_4d.dtype()
                )));
            }
        }

        let attn_probs = scores.softmax(-1)?;
        let attn_dropped = self.dropout.forward(&attn_probs)?;
        let ctx = attn_dropped
            .matmul(&v_proj)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape(&[b, l, e])?;
        let out_ble = self.out_proj.forward(&ctx)?;

        let out = if unbatched {
            out_ble.squeeze_dim(0)?
        } else if self.batch_first {
            out_ble
        } else {
            out_ble.transpose(0, 1)?.contiguous()?
        };

        let weights = if need_weights {
            let avg = attn_dropped.mean_dim(1, false)?;
            Some(if unbatched { avg.squeeze_dim(0)? } else { avg })
        } else {
            None
        };
        Ok((out, weights))
    }

    /// Self-attention convenience method `(x, x, x)`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Ok(self.forward_qkv(x, x, x, None, None, false, false)?.0)
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        let mut p = vec![self.in_proj_weight.clone()];
        if let Some(ref b) = self.in_proj_bias {
            p.push(b.clone());
        }
        p.extend(self.out_proj.parameters());
        p
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut p = vec![("in_proj_weight".to_string(), self.in_proj_weight.clone())];
        if let Some(ref b) = self.in_proj_bias {
            p.push(("in_proj_bias".to_string(), b.clone()));
        }
        for (name, t) in self.out_proj.named_parameters() {
            p.push((format!("out_proj.{name}"), t));
        }
        p
    }
}

impl Module for MultiheadAttention {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        MultiheadAttention::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        MultiheadAttention::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        MultiheadAttention::named_parameters(self)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
        self.out_proj.train(mode);
        self.dropout.train(mode);
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        self.in_proj_weight = convert_tensor(&self.in_proj_weight, device, dtype, true)?;
        if let Some(ref b) = self.in_proj_bias {
            self.in_proj_bias = Some(convert_tensor(b, device, dtype, true)?);
        }
        self.out_proj.to_device_dtype(device, dtype)?;
        Ok(())
    }
}
