//! Inverted `Dropout` and configurable feed-forward `MLP` blocks (`SwiGLU`, `GeGLU`, `ReluSquared`, `Gelu`).

use std::fmt;
use std::sync::Mutex;

use fire_tensor::{no_grad, Tensor};
use fire_types::{DType, Device, FireError, FireResult, Generator};

use crate::linear::Linear;
use crate::module::Module;

/// Inverted dropout layer matching `torch.nn.Dropout`.
///
/// In training mode with `0 < p < 1`, elements are independently kept with probability `1 - p`
/// and scaled by `1 / (1 - p)`. In evaluation mode or when `p == 0`, returns the input unchanged.
pub struct Dropout {
    pub p: f32,
    training: bool,
    rng: Mutex<Generator>,
}

impl Dropout {
    /// Creates a new `Dropout` layer with drop probability `p` in `[0.0, 1.0]` and deterministic `seed`.
    pub fn new(p: f32, seed: u64) -> FireResult<Self> {
        if !p.is_finite() || !(0.0..=1.0).contains(&p) {
            return Err(FireError::InvalidArgument(format!(
                "Dropout probability p must be in [0.0, 1.0], got {p}"
            )));
        }
        Ok(Self {
            p,
            training: true,
            rng: Mutex::new(Generator::new(seed)),
        })
    }

    /// Runs inverted dropout on `x`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        if !self.training || self.p == 0.0 {
            return Ok(x.clone());
        }
        if !x.dtype().is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "Dropout requires floating-point input, got {}",
                x.dtype()
            )));
        }
        if self.p == 1.0 {
            let zeros = Tensor::zeros(x.dims(), x.dtype(), x.device())?;
            return x.mul(&zeros);
        }
        if x.device() == Device::Meta {
            let mask = Tensor::zeros(x.dims(), x.dtype(), Device::Meta)?;
            return x.mul(&mask);
        }

        let scale = 1.0f32 / (1.0f32 - self.p);
        let numel = x.numel();
        let mask_vals = {
            let mut rng = self.rng.lock().unwrap_or_else(|e| e.into_inner());
            let mut vals = Vec::with_capacity(numel);
            for _ in 0..numel {
                let u = rng.next_uniform_f32(0.0, 1.0);
                vals.push(if u >= self.p { scale } else { 0.0 });
            }
            vals
        };

        let mask = no_grad(|| -> FireResult<Tensor> {
            let m = Tensor::from_f32(&mask_vals, x.dims(), x.device())?;
            if x.dtype() == DType::F32 {
                Ok(m)
            } else {
                m.to_dtype(x.dtype())
            }
        })?;
        x.mul(&mask)
    }

    /// Sets training (`true`) or evaluation (`false`) mode.
    pub fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    /// Sets evaluation mode.
    pub fn eval(&mut self) {
        self.training = false;
    }

    /// Returns `true` when in training mode.
    #[inline]
    pub fn is_training(&self) -> bool {
        self.training
    }
}

impl Clone for Dropout {
    fn clone(&self) -> Self {
        let gen = self.rng.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Self {
            p: self.p,
            training: self.training,
            rng: Mutex::new(gen),
        }
    }
}

impl fmt::Debug for Dropout {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Dropout")
            .field("p", &self.p)
            .field("training", &self.training)
            .finish()
    }
}

impl Module for Dropout {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Dropout::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn is_training(&self) -> bool {
        self.training
    }
}

/// Activation family supported by [`MLP`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MlpActivation {
    /// Gated SiLU: `down(silu(gate(x)) * up(x))`.
    SwiGLU,
    /// Gated GELU: `down(gelu(gate(x)) * up(x))`.
    GeGLU,
    /// Squared ReLU: `down(relu(up(x))^2)`.
    ReluSquared,
    /// Standard GELU: `down(gelu(up(x)))`.
    Gelu,
}

impl MlpActivation {
    #[inline]
    fn is_gated(self) -> bool {
        matches!(self, Self::SwiGLU | Self::GeGLU)
    }
}

/// Feed-forward MLP block supporting gated (`SwiGLU`, `GeGLU`) and ungated (`ReluSquared`, `Gelu`)
/// Transformer architectures.
#[derive(Debug, Clone)]
#[allow(clippy::upper_case_acronyms)]
pub struct MLP {
    gate_proj: Option<Linear>,
    up_proj: Linear,
    down_proj: Linear,
    activation: MlpActivation,
}

impl MLP {
    /// Constructs a new `MLP` block mapping `[..., in_dim] -> [..., in_dim]` via `hidden_dim`.
    pub fn new(
        in_dim: usize,
        hidden_dim: usize,
        activation: MlpActivation,
        bias: bool,
        seed: u64,
        device: Device,
    ) -> FireResult<Self> {
        if in_dim == 0 || hidden_dim == 0 {
            return Err(FireError::InvalidArgument(format!(
                "MLP dimensions must be > 0, got in_dim={in_dim}, hidden_dim={hidden_dim}"
            )));
        }
        let (gate_proj, up_proj, down_proj) = if activation.is_gated() {
            let gate = Linear::new(in_dim, hidden_dim, bias, seed, device)?;
            let up = Linear::new(in_dim, hidden_dim, bias, seed.wrapping_add(1), device)?;
            let down = Linear::new(hidden_dim, in_dim, bias, seed.wrapping_add(2), device)?;
            (Some(gate), up, down)
        } else {
            let up = Linear::new(in_dim, hidden_dim, bias, seed, device)?;
            let down = Linear::new(hidden_dim, in_dim, bias, seed.wrapping_add(1), device)?;
            (None, up, down)
        };
        Ok(Self {
            gate_proj,
            up_proj,
            down_proj,
            activation,
        })
    }

    /// Constructs a bias-free `SwiGLU` MLP from exact weight tensors
    /// `w_gate [H, D]`, `w_up [H, D]`, and `w_down [D, H]`.
    pub fn from_swiglu_weights(w_gate: Tensor, w_up: Tensor, w_down: Tensor) -> FireResult<Self> {
        let gate = Linear::from_weights(w_gate, None)?;
        let up = Linear::from_weights(w_up, None)?;
        let down = Linear::from_weights(w_down, None)?;
        Self::from_parts(Some(gate), up, down, MlpActivation::SwiGLU)
    }

    /// Constructs an `MLP` from explicit [`Linear`] projection layers and `activation`.
    pub fn from_parts(
        gate_proj: Option<Linear>,
        up_proj: Linear,
        down_proj: Linear,
        activation: MlpActivation,
    ) -> FireResult<Self> {
        if activation.is_gated() && gate_proj.is_none() {
            return Err(FireError::InvalidArgument(format!(
                "MLP with {activation:?} activation requires gate_proj"
            )));
        }
        if !activation.is_gated() && gate_proj.is_some() {
            return Err(FireError::InvalidArgument(format!(
                "MLP with {activation:?} activation must not provide gate_proj"
            )));
        }
        let in_dim = up_proj.in_features();
        let hidden_dim = up_proj.out_features();
        if let Some(ref g) = gate_proj {
            if g.in_features() != in_dim || g.out_features() != hidden_dim {
                return Err(FireError::ShapeMismatch(format!(
                    "MLP gate_proj [{}, {}] does not match up_proj [{hidden_dim}, {in_dim}]",
                    g.out_features(),
                    g.in_features()
                )));
            }
        }
        if down_proj.in_features() != hidden_dim || down_proj.out_features() != in_dim {
            return Err(FireError::ShapeMismatch(format!(
                "MLP down_proj [{}, {}] incompatible with in_dim={in_dim}, hidden_dim={hidden_dim}",
                down_proj.out_features(),
                down_proj.in_features()
            )));
        }
        Ok(Self {
            gate_proj,
            up_proj,
            down_proj,
            activation,
        })
    }

    #[inline]
    pub fn gate_proj(&self) -> Option<&Linear> {
        self.gate_proj.as_ref()
    }

    #[inline]
    pub fn up_proj(&self) -> &Linear {
        &self.up_proj
    }

    #[inline]
    pub fn down_proj(&self) -> &Linear {
        &self.down_proj
    }

    #[inline]
    pub fn activation(&self) -> MlpActivation {
        self.activation
    }

    #[inline]
    pub fn in_dim(&self) -> usize {
        self.up_proj.in_features()
    }

    #[inline]
    pub fn hidden_dim(&self) -> usize {
        self.up_proj.out_features()
    }

    /// Moves all projections to `dev`, preserving `requires_grad` flags.
    pub fn to_device(&self, dev: Device) -> FireResult<Self> {
        let gate_proj = match &self.gate_proj {
            Some(g) => Some(g.to_device(dev)?),
            None => None,
        };
        Ok(Self {
            gate_proj,
            up_proj: self.up_proj.to_device(dev)?,
            down_proj: self.down_proj.to_device(dev)?,
            activation: self.activation,
        })
    }

    /// Runs the configured feed-forward transformation on `x [..., in_dim]`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        let hidden = match self.activation {
            MlpActivation::SwiGLU => {
                let gate = self
                    .gate_proj
                    .as_ref()
                    .ok_or_else(|| {
                        FireError::InvalidArgument("SwiGLU MLP missing gate_proj".into())
                    })?
                    .forward(x)?
                    .silu()?;
                let up = self.up_proj.forward(x)?;
                gate.mul(&up)?
            }
            MlpActivation::GeGLU => {
                let gate = self
                    .gate_proj
                    .as_ref()
                    .ok_or_else(|| {
                        FireError::InvalidArgument("GeGLU MLP missing gate_proj".into())
                    })?
                    .forward(x)?
                    .gelu()?;
                let up = self.up_proj.forward(x)?;
                gate.mul(&up)?
            }
            MlpActivation::ReluSquared => self.up_proj.forward(x)?.relu()?.square()?,
            MlpActivation::Gelu => self.up_proj.forward(x)?.gelu()?,
        };
        self.down_proj.forward(&hidden)
    }

    /// Returns all parameter tensors in deterministic order (`gate_proj`, `up_proj`, `down_proj`).
    pub fn parameters(&self) -> Vec<Tensor> {
        let mut params = Vec::with_capacity(6);
        if let Some(ref g) = self.gate_proj {
            params.extend(g.parameters());
        }
        params.extend(self.up_proj.parameters());
        params.extend(self.down_proj.parameters());
        params
    }

    /// Returns named parameters prefixed by projection (`gate_proj.*`, `up_proj.*`, `down_proj.*`).
    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut out = Vec::with_capacity(6);
        if let Some(ref g) = self.gate_proj {
            for (name, t) in g.named_parameters() {
                out.push((format!("gate_proj.{name}"), t));
            }
        }
        for (name, t) in self.up_proj.named_parameters() {
            out.push((format!("up_proj.{name}"), t));
        }
        for (name, t) in self.down_proj.named_parameters() {
            out.push((format!("down_proj.{name}"), t));
        }
        out
    }
}

impl Module for MLP {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        MLP::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        MLP::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        MLP::named_parameters(self)
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        if let Some(ref mut g) = self.gate_proj {
            g.to_device_dtype(device, dtype)?;
        }
        self.up_proj.to_device_dtype(device, dtype)?;
        self.down_proj.to_device_dtype(device, dtype)?;
        Ok(())
    }
}
