//! Channel-wise dropouts (`Dropout1d`, `Dropout2d`, `Dropout3d`) and self-normalizing
//! `AlphaDropout` matching PyTorch 2.14.1.

use std::fmt;
use std::sync::Mutex;

use fire_tensor::{no_grad, Tensor};
use fire_types::{DType, Device, FireError, FireResult, Generator};

use crate::module::Module;

fn validate_float_tensor(op: &str, x: &Tensor) -> FireResult<()> {
    if !x.dtype().is_floating_point() {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: expected floating-point dtype, got {}",
            x.dtype()
        )));
    }
    Ok(())
}

fn validate_dropout_prob(op: &str, p: f32) -> FireResult<()> {
    if !p.is_finite() || !(0.0..=1.0).contains(&p) {
        return Err(FireError::InvalidArgument(format!(
            "{op} probability p must be in [0.0, 1.0], got {p}"
        )));
    }
    Ok(())
}

/// Shared channel-wise inverted dropout over `spatial_dims` trailing axes (`1`, `2`, or `3`).
///
/// Supports both unbatched `[C, S...]` and batched `[N, C, S...]` inputs on CPU, iGPU
/// (`cpu_fallback_ops == 0`), and `Meta`.
fn channel_dropout_forward(
    op: &str,
    spatial_dims: usize,
    p: f32,
    training: bool,
    rng: &Mutex<Generator>,
    x: &Tensor,
) -> FireResult<Tensor> {
    validate_float_tensor(op, x)?;
    let rank = x.rank();
    let min_rank = spatial_dims + 1;
    let max_rank = spatial_dims + 2;
    if rank < min_rank || rank > max_rank {
        return Err(FireError::ShapeMismatch(format!(
            "{op} expects {min_rank}D or {max_rank}D input, got {}",
            x.shape()
        )));
    }
    if !training || p == 0.0 || x.numel() == 0 {
        return Ok(x.clone());
    }
    if p == 1.0 {
        let zeros = Tensor::zeros(x.dims(), x.dtype(), x.device())?;
        return x.mul(&zeros);
    }

    let prefix_len = rank - spatial_dims;
    let mut mask_shape = Vec::with_capacity(rank);
    mask_shape.extend_from_slice(&x.dims()[..prefix_len]);
    mask_shape.resize(rank, 1);

    if x.device() == Device::Meta {
        let mask = Tensor::zeros(&mask_shape, x.dtype(), Device::Meta)?;
        return x.mul(&mask);
    }

    let num_channels: usize = x.dims()[..prefix_len].iter().copied().product();
    let dtype = x.dtype();
    let device = x.device();

    let mask = if dtype == DType::F64 {
        let scale = 1.0 / (1.0 - f64::from(p));
        let vals = {
            let mut gen = rng.lock().unwrap_or_else(|e| e.into_inner());
            let mut v = Vec::with_capacity(num_channels);
            for _ in 0..num_channels {
                v.push(if gen.next_uniform_f32(0.0, 1.0) >= p {
                    scale
                } else {
                    0.0
                });
            }
            v
        };
        no_grad(|| Tensor::from_f64(&vals, &mask_shape, device))?
    } else {
        let scale = 1.0f32 / (1.0f32 - p);
        let vals = {
            let mut gen = rng.lock().unwrap_or_else(|e| e.into_inner());
            let mut v = Vec::with_capacity(num_channels);
            for _ in 0..num_channels {
                v.push(if gen.next_uniform_f32(0.0, 1.0) >= p {
                    scale
                } else {
                    0.0
                });
            }
            v
        };
        no_grad(|| -> FireResult<Tensor> {
            let m = Tensor::from_f32(&vals, &mask_shape, device)?;
            if dtype == DType::F32 {
                Ok(m)
            } else {
                m.to_dtype(dtype)
            }
        })?
    };

    x.mul(&mask)
}

/// 1D channel dropout (`[N, C, L]` or `[C, L]`) matching `torch.nn.Dropout1d`.
pub struct Dropout1d {
    pub p: f32,
    training: bool,
    rng: Mutex<Generator>,
}

impl Dropout1d {
    /// Creates a `Dropout1d` layer with drop probability `p` in `[0.0, 1.0]` and deterministic `seed`.
    pub fn new(p: f32, seed: u64) -> FireResult<Self> {
        validate_dropout_prob("Dropout1d", p)?;
        Ok(Self {
            p,
            training: true,
            rng: Mutex::new(Generator::new(seed)),
        })
    }

    /// Zeroes entire 1D channels independently with probability `self.p` during training.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        channel_dropout_forward("Dropout1d", 1, self.p, self.training, &self.rng, x)
    }

    pub fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    pub fn eval(&mut self) {
        self.training = false;
    }

    #[inline]
    pub fn is_training(&self) -> bool {
        self.training
    }
}

impl Clone for Dropout1d {
    fn clone(&self) -> Self {
        let gen = self.rng.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Self {
            p: self.p,
            training: self.training,
            rng: Mutex::new(gen),
        }
    }
}

impl fmt::Debug for Dropout1d {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Dropout1d")
            .field("p", &self.p)
            .field("training", &self.training)
            .finish()
    }
}

impl Module for Dropout1d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Dropout1d::forward(self, x)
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

/// 2D spatial feature-map dropout (`[N, C, H, W]` or `[C, H, W]`) matching `torch.nn.Dropout2d`.
pub struct Dropout2d {
    pub p: f32,
    training: bool,
    rng: Mutex<Generator>,
}

impl Dropout2d {
    /// Creates a `Dropout2d` layer with drop probability `p` in `[0.0, 1.0]` and deterministic `seed`.
    pub fn new(p: f32, seed: u64) -> FireResult<Self> {
        validate_dropout_prob("Dropout2d", p)?;
        Ok(Self {
            p,
            training: true,
            rng: Mutex::new(Generator::new(seed)),
        })
    }

    /// Zeroes entire 2D feature maps independently with probability `self.p` during training.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        channel_dropout_forward("Dropout2d", 2, self.p, self.training, &self.rng, x)
    }

    pub fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    pub fn eval(&mut self) {
        self.training = false;
    }

    #[inline]
    pub fn is_training(&self) -> bool {
        self.training
    }
}

impl Clone for Dropout2d {
    fn clone(&self) -> Self {
        let gen = self.rng.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Self {
            p: self.p,
            training: self.training,
            rng: Mutex::new(gen),
        }
    }
}

impl fmt::Debug for Dropout2d {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Dropout2d")
            .field("p", &self.p)
            .field("training", &self.training)
            .finish()
    }
}

impl Module for Dropout2d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Dropout2d::forward(self, x)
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

/// 3D volumetric feature-map dropout (`[N, C, D, H, W]` or `[C, D, H, W]`) matching `torch.nn.Dropout3d`.
pub struct Dropout3d {
    pub p: f32,
    training: bool,
    rng: Mutex<Generator>,
}

impl Dropout3d {
    /// Creates a `Dropout3d` layer with drop probability `p` in `[0.0, 1.0]` and deterministic `seed`.
    pub fn new(p: f32, seed: u64) -> FireResult<Self> {
        validate_dropout_prob("Dropout3d", p)?;
        Ok(Self {
            p,
            training: true,
            rng: Mutex::new(Generator::new(seed)),
        })
    }

    /// Zeroes entire 3D feature maps independently with probability `self.p` during training.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        channel_dropout_forward("Dropout3d", 3, self.p, self.training, &self.rng, x)
    }

    pub fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    pub fn eval(&mut self) {
        self.training = false;
    }

    #[inline]
    pub fn is_training(&self) -> bool {
        self.training
    }
}

impl Clone for Dropout3d {
    fn clone(&self) -> Self {
        let gen = self.rng.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Self {
            p: self.p,
            training: self.training,
            rng: Mutex::new(gen),
        }
    }
}

impl fmt::Debug for Dropout3d {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Dropout3d")
            .field("p", &self.p)
            .field("training", &self.training)
            .finish()
    }
}

impl Module for Dropout3d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Dropout3d::forward(self, x)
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

/// Self-normalizing SELU Alpha Dropout matching `torch.nn.AlphaDropout`.
///
/// Uses exact PyTorch constants `alpha = -1.7580993408473766`, `keep_prob = 1 - p`,
/// `a = (keep_prob + alpha^2 * keep_prob * (1 - keep_prob))^-0.5`,
/// `b = -a * (1 - keep_prob) * alpha`, and computes
/// `y = a * (x * mask + alpha * (1 - mask)) + b`.
pub struct AlphaDropout {
    pub p: f32,
    training: bool,
    rng: Mutex<Generator>,
}

impl AlphaDropout {
    /// Exact PyTorch SELU negative saturation point (`-SELU_ALPHA * SELU_SCALE`).
    pub const ALPHA: f64 = -1.758_099_340_847_376_6;

    /// Creates an `AlphaDropout` layer with drop probability `p` in `[0.0, 1.0]` and deterministic `seed`.
    pub fn new(p: f32, seed: u64) -> FireResult<Self> {
        validate_dropout_prob("AlphaDropout", p)?;
        Ok(Self {
            p,
            training: true,
            rng: Mutex::new(Generator::new(seed)),
        })
    }

    /// Runs self-normalizing alpha dropout on `x` (CPU, iGPU `cpu_fallback_ops == 0`, and `Meta`).
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        validate_float_tensor("AlphaDropout", x)?;
        if !self.training || self.p == 0.0 || x.numel() == 0 {
            return Ok(x.clone());
        }
        if self.p == 1.0 {
            let zeros = Tensor::zeros(x.dims(), x.dtype(), x.device())?;
            return x.mul(&zeros);
        }
        if x.device() == Device::Meta {
            let mask = Tensor::zeros(x.dims(), x.dtype(), Device::Meta)?;
            return x.mul(&mask);
        }

        let keep_prob = 1.0 - f64::from(self.p);
        let alpha = Self::ALPHA;
        let a = (keep_prob + alpha * alpha * keep_prob * (1.0 - keep_prob)).powf(-0.5);
        let b = -a * (1.0 - keep_prob) * alpha;
        let drop_shift = a * alpha + b;

        let numel = x.numel();
        let dtype = x.dtype();
        let device = x.device();

        let (scale_t, shift_t) = if dtype == DType::F64 {
            let (scale_vals, shift_vals) = {
                let mut gen = self.rng.lock().unwrap_or_else(|e| e.into_inner());
                let mut sv = Vec::with_capacity(numel);
                let mut bv = Vec::with_capacity(numel);
                for _ in 0..numel {
                    if gen.next_uniform_f32(0.0, 1.0) >= self.p {
                        sv.push(a);
                        bv.push(b);
                    } else {
                        sv.push(0.0);
                        bv.push(drop_shift);
                    }
                }
                (sv, bv)
            };
            no_grad(|| -> FireResult<(Tensor, Tensor)> {
                Ok((
                    Tensor::from_f64(&scale_vals, x.dims(), device)?,
                    Tensor::from_f64(&shift_vals, x.dims(), device)?,
                ))
            })?
        } else {
            let a32 = a as f32;
            let b32 = b as f32;
            let drop_shift32 = drop_shift as f32;
            let (scale_vals, shift_vals) = {
                let mut gen = self.rng.lock().unwrap_or_else(|e| e.into_inner());
                let mut sv = Vec::with_capacity(numel);
                let mut bv = Vec::with_capacity(numel);
                for _ in 0..numel {
                    if gen.next_uniform_f32(0.0, 1.0) >= self.p {
                        sv.push(a32);
                        bv.push(b32);
                    } else {
                        sv.push(0.0);
                        bv.push(drop_shift32);
                    }
                }
                (sv, bv)
            };
            no_grad(|| -> FireResult<(Tensor, Tensor)> {
                let s = Tensor::from_f32(&scale_vals, x.dims(), device)?;
                let sh = Tensor::from_f32(&shift_vals, x.dims(), device)?;
                if dtype == DType::F32 {
                    Ok((s, sh))
                } else {
                    Ok((s.to_dtype(dtype)?, sh.to_dtype(dtype)?))
                }
            })?
        };

        x.mul(&scale_t)?.add(&shift_t)
    }

    pub fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    pub fn eval(&mut self) {
        self.training = false;
    }

    #[inline]
    pub fn is_training(&self) -> bool {
        self.training
    }
}

impl Clone for AlphaDropout {
    fn clone(&self) -> Self {
        let gen = self.rng.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Self {
            p: self.p,
            training: self.training,
            rng: Mutex::new(gen),
        }
    }
}

impl fmt::Debug for AlphaDropout {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AlphaDropout")
            .field("p", &self.p)
            .field("training", &self.training)
            .finish()
    }
}

impl Module for AlphaDropout {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        AlphaDropout::forward(self, x)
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
