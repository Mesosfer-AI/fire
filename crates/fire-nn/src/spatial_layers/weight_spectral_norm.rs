//! `WeightNormLinear`, `SpectralNormLinear`, and convenience constructors matching
//! `torch.nn.utils.weight_norm` and `torch.nn.utils.spectral_norm`.

use fire_tensor::{no_grad, Tensor};
use fire_types::{DType, Device, FireError, FireResult, Generator};

use super::cast_dtype;
use crate::linear::Linear;
use crate::module::{convert_tensor, Module};

fn linear_nd(x: &Tensor, weight: &Tensor, bias: Option<&Tensor>) -> FireResult<Tensor> {
    if x.rank() < 2 {
        return Err(FireError::ShapeMismatch(format!(
            "Linear layer expects rank >= 2 input, got {}",
            x.shape()
        )));
    }
    let in_f = weight.dims()[1];
    let out_f = weight.dims()[0];
    let last = x.dims()[x.rank() - 1];
    if last != in_f {
        return Err(FireError::ShapeMismatch(format!(
            "Linear trailing dim {last} != weight in_features {in_f}"
        )));
    }
    let wt = weight.t()?;
    if x.rank() == 2 {
        let y = x.matmul(&wt)?;
        return match bias {
            Some(b) => y.add(b),
            None => Ok(y),
        };
    }
    let leading = &x.dims()[..x.rank() - 1];
    let rows: usize = leading.iter().copied().product();
    let mut y2d = x.reshape(&[rows, in_f])?.matmul(&wt)?;
    if let Some(b) = bias {
        y2d = y2d.add(b)?;
    }
    let mut out_dims = leading.to_vec();
    out_dims.push(out_f);
    y2d.reshape(&out_dims)
}

/// Weight-normalized [`Linear`] wrapper (`weight = weight_g * weight_v / ||weight_v||_dim`)
/// matching `torch.nn.utils.weight_norm`.
#[derive(Debug, Clone)]
pub struct WeightNormLinear {
    pub weight_g: Tensor,
    pub weight_v: Tensor,
    pub bias: Option<Tensor>,
    pub dim: usize,
    training: bool,
}

impl WeightNormLinear {
    /// Applies weight normalization to `linear` along `dim` (`0` = per output neuron, `1`/`-1` = per input feature).
    pub fn from_linear(linear: &Linear, dim: isize) -> FireResult<Self> {
        let w = linear.weight();
        let resolved = w.shape().resolve_dim(dim)?;
        let reduce_dim: isize = if resolved == 0 { 1 } else { 0 };
        let (weight_g, weight_v, bias) = no_grad(|| -> FireResult<_> {
            let v = w.clone_tensor()?;
            let g = v.vector_norm(2.0, &[reduce_dim], true)?.clone_tensor()?;
            let b = match linear.bias() {
                Some(bt) => Some(bt.clone_tensor()?.with_requires_grad(bt.requires_grad())),
                None => None,
            };
            Ok((
                g.with_requires_grad(w.requires_grad()),
                v.with_requires_grad(w.requires_grad()),
                b,
            ))
        })?;
        Ok(Self {
            weight_g,
            weight_v,
            bias,
            dim: resolved,
            training: true,
        })
    }

    /// Computes the effective weight tensor `weight_g * weight_v / ||weight_v||_dim`.
    pub fn effective_weight(&self) -> FireResult<Tensor> {
        let reduce_dim: isize = if self.dim == 0 { 1 } else { 0 };
        let norm = self.weight_v.vector_norm(2.0, &[reduce_dim], true)?;
        self.weight_v.mul(&self.weight_g.div(&norm)?)
    }

    /// Reconstructs a plain [`Linear`] module with the current effective weight and bias.
    pub fn remove_weight_norm(&self) -> FireResult<Linear> {
        let (w, b) = no_grad(|| -> FireResult<_> {
            let eff = self.effective_weight()?.clone_tensor()?;
            let req = self.weight_g.requires_grad() || self.weight_v.requires_grad();
            let b = match &self.bias {
                Some(bt) => Some(bt.clone_tensor()?.with_requires_grad(bt.requires_grad())),
                None => None,
            };
            Ok((eff.with_requires_grad(req), b))
        })?;
        Linear::from_tensors(w, b)
    }

    /// Runs the weight-normalized linear projection on `x [..., in_features]`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        let w = self.effective_weight()?;
        linear_nd(x, &w, self.bias.as_ref())
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        let mut p = vec![self.weight_g.clone(), self.weight_v.clone()];
        if let Some(ref b) = self.bias {
            p.push(b.clone());
        }
        p
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut p = vec![
            ("weight_g".to_string(), self.weight_g.clone()),
            ("weight_v".to_string(), self.weight_v.clone()),
        ];
        if let Some(ref b) = self.bias {
            p.push(("bias".to_string(), b.clone()));
        }
        p
    }
}

impl Module for WeightNormLinear {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        WeightNormLinear::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        WeightNormLinear::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        WeightNormLinear::named_parameters(self)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        self.weight_g = convert_tensor(&self.weight_g, device, dtype, true)?;
        self.weight_v = convert_tensor(&self.weight_v, device, dtype, true)?;
        if let Some(ref b) = self.bias {
            self.bias = Some(convert_tensor(b, device, dtype, true)?);
        }
        Ok(())
    }
}

/// Convenience constructor matching `torch.nn.utils.weight_norm(linear, dim=0)`.
pub fn weight_norm(linear: &Linear, dim: isize) -> FireResult<WeightNormLinear> {
    WeightNormLinear::from_linear(linear, dim)
}

fn normalize_l2_1d(v: &Tensor, eps: f32) -> FireResult<Tensor> {
    let norm = v.vector_norm(2.0, &[0], false)?;
    let denom = norm.clamp(Some(f64::from(eps)), None)?;
    v.div(&denom)
}

/// Spectral-normalized [`Linear`] wrapper (`w_bar = weight_orig / (u^T W v)`) matching
/// `torch.nn.utils.spectral_norm`.
#[derive(Debug, Clone)]
pub struct SpectralNormLinear {
    pub weight_orig: Tensor,
    pub bias: Option<Tensor>,
    pub u: Tensor,
    pub v: Tensor,
    pub n_power_iterations: usize,
    pub eps: f32,
    training: bool,
}

impl SpectralNormLinear {
    /// Wraps `linear` with spectral normalization (`n_power_iterations`, `eps`).
    pub fn from_linear(linear: &Linear, n_power_iterations: usize, eps: f32) -> FireResult<Self> {
        if !eps.is_finite() || eps <= 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "SpectralNormLinear eps must be finite and > 0, got {eps}"
            )));
        }
        let w = linear.weight();
        let (out_f, in_f) = (w.dims()[0], w.dims()[1]);
        let dtype = w.dtype();
        let device = w.device();

        let (weight_orig, bias, u, v) = no_grad(|| -> FireResult<_> {
            let w_copy = w.clone_tensor()?.with_requires_grad(w.requires_grad());
            let b_copy = match linear.bias() {
                Some(bt) => Some(bt.clone_tensor()?.with_requires_grad(bt.requires_grad())),
                None => None,
            };
            let (u_init, v_init) = if device == Device::Meta {
                (
                    Tensor::zeros(&[out_f], dtype, Device::Meta)?,
                    Tensor::zeros(&[in_f], dtype, Device::Meta)?,
                )
            } else {
                let mut rng = Generator::new(42);
                let u0 = cast_dtype(&Tensor::randn_with_gen(&[out_f], &mut rng, device)?, dtype)?;
                let mut u_cur = normalize_l2_1d(&u0, eps)?;
                let mut v_cur = normalize_l2_1d(&w_copy.detach().t()?.matmul(&u_cur)?, eps)?;
                let warmup = n_power_iterations.max(1);
                for _ in 0..warmup {
                    v_cur = normalize_l2_1d(&w_copy.detach().t()?.matmul(&u_cur)?, eps)?;
                    u_cur = normalize_l2_1d(&w_copy.detach().matmul(&v_cur)?, eps)?;
                }
                (u_cur, v_cur)
            };
            Ok((w_copy, b_copy, u_init, v_init))
        })?;

        Ok(Self {
            weight_orig,
            bias,
            u,
            v,
            n_power_iterations,
            eps,
            training: true,
        })
    }

    /// Deterministically sets singular vector buffers `u [out_features]` and `v [in_features]`.
    pub fn set_u_v(&mut self, u: Tensor, v: Tensor) -> FireResult<()> {
        let (out_f, in_f) = (self.weight_orig.dims()[0], self.weight_orig.dims()[1]);
        if u.rank() != 1 || u.dims()[0] != out_f {
            return Err(FireError::ShapeMismatch(format!(
                "SpectralNormLinear u expected [{out_f}], got {}",
                u.shape()
            )));
        }
        if v.rank() != 1 || v.dims()[0] != in_f {
            return Err(FireError::ShapeMismatch(format!(
                "SpectralNormLinear v expected [{in_f}], got {}",
                v.shape()
            )));
        }
        self.u = u.detach().clone_tensor()?;
        self.v = v.detach().clone_tensor()?;
        Ok(())
    }

    /// Computes the current spectral norm estimate `sigma = u^T W v` (differentiable wrt `weight_orig`).
    pub fn sigma(&self) -> FireResult<Tensor> {
        let u = self.u.detach().clone_tensor()?;
        let v = self.v.detach().clone_tensor()?;
        let w_v = self.weight_orig.matmul(&v)?;
        u.mul(&w_v)?.sum_dims(&[], false)
    }

    /// Computes the normalized weight `w_bar = weight_orig / sigma` without running power iterations.
    pub fn effective_weight(&self) -> FireResult<Tensor> {
        let s = self.sigma()?;
        self.weight_orig.div(&s)
    }

    /// Runs `n_power_iterations` power iteration updates on `(u, v)` in `train()` mode, then
    /// computes `x @ w_bar^T + bias`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        if self.training && self.n_power_iterations > 0 && self.weight_orig.device() != Device::Meta
        {
            no_grad(|| -> FireResult<()> {
                let w_det = self.weight_orig.detach();
                let wt_det = w_det.t()?;
                let mut cur_u = self.u.detach().clone_tensor()?;
                let mut cur_v = self.v.detach().clone_tensor()?;
                for _ in 0..self.n_power_iterations {
                    cur_v = normalize_l2_1d(&wt_det.matmul(&cur_u)?, self.eps)?;
                    cur_u = normalize_l2_1d(&w_det.matmul(&cur_v)?, self.eps)?;
                }
                self.u.copy_(&cur_u)?;
                self.v.copy_(&cur_v)?;
                Ok(())
            })?;
        }
        let w_bar = self.effective_weight()?;
        linear_nd(x, &w_bar, self.bias.as_ref())
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        let mut p = vec![self.weight_orig.clone()];
        if let Some(ref b) = self.bias {
            p.push(b.clone());
        }
        p
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut p = vec![("weight_orig".to_string(), self.weight_orig.clone())];
        if let Some(ref b) = self.bias {
            p.push(("bias".to_string(), b.clone()));
        }
        p
    }

    pub fn named_buffers(&self) -> Vec<(String, Tensor)> {
        vec![
            ("weight_u".to_string(), self.u.clone()),
            ("weight_v".to_string(), self.v.clone()),
        ]
    }
}

impl Module for SpectralNormLinear {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        SpectralNormLinear::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        SpectralNormLinear::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        SpectralNormLinear::named_parameters(self)
    }

    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        SpectralNormLinear::named_buffers(self)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        self.weight_orig = convert_tensor(&self.weight_orig, device, dtype, true)?;
        if let Some(ref b) = self.bias {
            self.bias = Some(convert_tensor(b, device, dtype, true)?);
        }
        self.u = convert_tensor(&self.u, device, dtype, false)?;
        self.v = convert_tensor(&self.v, device, dtype, false)?;
        Ok(())
    }
}

/// Convenience constructor matching `torch.nn.utils.spectral_norm(linear, n_power_iterations=1, eps=1e-12)`.
pub fn spectral_norm(
    linear: &Linear,
    n_power_iterations: usize,
    eps: f32,
) -> FireResult<SpectralNormLinear> {
    SpectralNormLinear::from_linear(linear, n_power_iterations, eps)
}
