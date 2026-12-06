//! Exact analytical forward-mode automatic differentiation (`DualTensor`, `jvp`, `jvp_multi`).
//!
//! All tangent propagation rules are expressed using pure differentiable `Tensor` operations
//! (never finite differences and never host readbacks), so forward-mode AD stays on-device,
//! supports all floating-point dtypes (`F32`, `F64`, `F16`, `BF16`), and composes with
//! reverse-mode autograd for forward-over-reverse Hessian computation.

use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, FireResult, Shape};

/// Creates a broadcast-compatible constant tensor matching `like`'s dtype and device
/// without widening 0-D scalar tensors.
#[inline]
fn scalar_like(val: f64, like: &Tensor) -> FireResult<Tensor> {
    let shape: &[usize] = if like.rank() == 0 { &[] } else { &[1] };
    Tensor::full_with_dtype(shape, val, like.dtype(), like.device())
}

/// Forward-mode dual number `(primal, tangent)` carrying an exact directional derivative
/// alongside its primal value.
#[derive(Debug, Clone)]
pub struct DualTensor {
    primal: Tensor,
    tangent: Tensor,
}

impl DualTensor {
    /// Constructs a [`DualTensor`] from `primal` and `tangent`, validating identical
    /// shape, dtype, and device.
    pub fn new(primal: Tensor, tangent: Tensor) -> FireResult<Self> {
        if primal.shape() != tangent.shape() {
            return Err(FireError::ShapeMismatch(format!(
                "DualTensor primal shape {} does not match tangent shape {}",
                primal.shape(),
                tangent.shape()
            )));
        }
        if primal.dtype() != tangent.dtype() {
            return Err(FireError::DTypeMismatch(format!(
                "DualTensor primal dtype {} does not match tangent dtype {}",
                primal.dtype(),
                tangent.dtype()
            )));
        }
        if primal.device() != tangent.device() {
            return Err(FireError::DeviceMismatch(format!(
                "DualTensor primal device {} does not match tangent device {}",
                primal.device(),
                tangent.device()
            )));
        }
        Ok(Self { primal, tangent })
    }

    /// Constructs a constant [`DualTensor`] with zero tangent matching `primal`.
    pub fn constant(primal: Tensor) -> FireResult<Self> {
        let tangent = primal.zeros_like()?;
        Ok(Self { primal, tangent })
    }

    /// Returns a reference to the primal value tensor.
    #[inline]
    pub fn primal(&self) -> &Tensor {
        &self.primal
    }

    /// Returns a reference to the tangent (directional derivative) tensor.
    #[inline]
    pub fn tangent(&self) -> &Tensor {
        &self.tangent
    }

    /// Consumes this dual tensor and returns `(primal, tangent)`.
    #[inline]
    pub fn into_parts(self) -> (Tensor, Tensor) {
        (self.primal, self.tangent)
    }

    /// Logical shape of the primal and tangent tensors.
    #[inline]
    pub fn shape(&self) -> &Shape {
        self.primal.shape()
    }

    /// Logical dimension sizes of the primal and tangent tensors.
    #[inline]
    pub fn dims(&self) -> &[usize] {
        self.primal.dims()
    }

    /// Number of dimensions (rank).
    #[inline]
    pub fn rank(&self) -> usize {
        self.primal.rank()
    }

    /// Total number of logical elements.
    #[inline]
    pub fn numel(&self) -> usize {
        self.primal.numel()
    }

    /// Scalar data type.
    #[inline]
    pub fn dtype(&self) -> DType {
        self.primal.dtype()
    }

    /// Device on which the primal and tangent reside.
    #[inline]
    pub fn device(&self) -> Device {
        self.primal.device()
    }

    // ------------------------------------------------------------------------
    // Arithmetic & Broadcast Binary Ops
    // ------------------------------------------------------------------------

    /// Broadcasted addition `(a + b, da + db)`.
    pub fn add(&self, other: &Self) -> FireResult<Self> {
        let primal = self.primal.add(&other.primal)?;
        let tangent = self.tangent.add(&other.tangent)?;
        Ok(Self { primal, tangent })
    }

    /// Broadcasted subtraction `(a - b, da - db)`.
    pub fn sub(&self, other: &Self) -> FireResult<Self> {
        let primal = self.primal.sub(&other.primal)?;
        let tangent = self.tangent.sub(&other.tangent)?;
        Ok(Self { primal, tangent })
    }

    /// Broadcasted multiplication `(a * b, da * b + a * db)`.
    pub fn mul(&self, other: &Self) -> FireResult<Self> {
        let primal = self.primal.mul(&other.primal)?;
        let tangent = self
            .tangent
            .mul(&other.primal)?
            .add(&self.primal.mul(&other.tangent)?)?;
        Ok(Self { primal, tangent })
    }

    /// Broadcasted division `(a / b, (da - (a / b) * db) / b)`.
    pub fn div(&self, other: &Self) -> FireResult<Self> {
        let primal = self.primal.div(&other.primal)?;
        let tangent = self
            .tangent
            .sub(&primal.mul(&other.tangent)?)?
            .div(&other.primal)?;
        Ok(Self { primal, tangent })
    }

    /// Elementwise scalar power `(x^p, p * x^(p - 1) * dx)`.
    pub fn pow_scalar(&self, exp: f64) -> FireResult<Self> {
        let primal = self.primal.pow_scalar(exp)?;
        let tangent = if exp == 0.0 {
            let zero = scalar_like(0.0, &self.tangent)?;
            self.tangent.mul(&zero)?
        } else if exp == 1.0 {
            self.tangent.clone()
        } else if exp == 2.0 {
            let two = scalar_like(2.0, &self.primal)?;
            self.primal.mul(&two)?.mul(&self.tangent)?
        } else if exp == 3.0 {
            let three = scalar_like(3.0, &self.primal)?;
            self.primal.square()?.mul(&three)?.mul(&self.tangent)?
        } else {
            let exp_t = scalar_like(exp, &self.primal)?;
            self.primal
                .pow_scalar(exp - 1.0)?
                .mul(&exp_t)?
                .mul(&self.tangent)?
        };
        Ok(Self { primal, tangent })
    }

    /// N-D broadcasting matrix multiplication `(a @ b, da @ b + a @ db)`.
    pub fn matmul(&self, other: &Self) -> FireResult<Self> {
        let primal = self.primal.matmul(&other.primal)?;
        let tangent = self
            .tangent
            .matmul(&other.primal)?
            .add(&self.primal.matmul(&other.tangent)?)?;
        Ok(Self { primal, tangent })
    }

    /// Linear projection `self @ weight^T + bias` supporting 1D, 2D, and N-D inputs.
    pub fn linear(&self, weight: &Self, bias: Option<&Self>) -> FireResult<Self> {
        if weight.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "DualTensor::linear expects 2D weight [out_f, in_f], got {}",
                weight.shape()
            )));
        }
        if self.rank() == 0 {
            return Err(FireError::ShapeMismatch(
                "DualTensor::linear expects input rank >= 1".into(),
            ));
        }
        let in_f = weight.dims()[1];
        let out_f = weight.dims()[0];
        let last = self.dims()[self.rank() - 1];
        if last != in_f {
            return Err(FireError::ShapeMismatch(format!(
                "DualTensor::linear input trailing dim {last} does not match weight in_features {in_f}"
            )));
        }
        let wt = weight.t()?;
        let y = self.matmul(&wt)?;
        if let Some(b) = bias {
            if b.rank() != 1 || b.dims()[0] != out_f {
                return Err(FireError::ShapeMismatch(format!(
                    "DualTensor::linear bias expected shape [{out_f}], got {}",
                    b.shape()
                )));
            }
            y.add(b)
        } else {
            Ok(y)
        }
    }

    /// Scalar addition `(x + c, dx)`.
    pub fn add_scalar(&self, scalar: f64) -> FireResult<Self> {
        let c = scalar_like(scalar, &self.primal)?;
        Ok(Self {
            primal: self.primal.add(&c)?,
            tangent: self.tangent.clone(),
        })
    }

    /// Scalar multiplication `(c * x, c * dx)`.
    pub fn mul_scalar(&self, scalar: f64) -> FireResult<Self> {
        let c = scalar_like(scalar, &self.primal)?;
        Ok(Self {
            primal: self.primal.mul(&c)?,
            tangent: self.tangent.mul(&c)?,
        })
    }

    /// Elementwise negation `(-x, -dx)`.
    pub fn neg(&self) -> FireResult<Self> {
        Ok(Self {
            primal: self.primal.neg()?,
            tangent: self.tangent.neg()?,
        })
    }

    // ------------------------------------------------------------------------
    // Unary & Activation Ops
    // ------------------------------------------------------------------------

    /// Elementwise sine `(sin(x), cos(x) * dx)`.
    pub fn sin(&self) -> FireResult<Self> {
        let primal = self.primal.sin()?;
        let tangent = self.primal.cos()?.mul(&self.tangent)?;
        Ok(Self { primal, tangent })
    }

    /// Elementwise cosine `(cos(x), -sin(x) * dx)`.
    pub fn cos(&self) -> FireResult<Self> {
        let primal = self.primal.cos()?;
        let tangent = self.primal.sin()?.neg()?.mul(&self.tangent)?;
        Ok(Self { primal, tangent })
    }

    /// Elementwise exponential `(exp(x), exp(x) * dx)`.
    pub fn exp(&self) -> FireResult<Self> {
        let primal = self.primal.exp()?;
        let tangent = primal.mul(&self.tangent)?;
        Ok(Self { primal, tangent })
    }

    /// Elementwise natural logarithm `(ln(x), dx / x)`.
    pub fn log(&self) -> FireResult<Self> {
        let primal = self.primal.log()?;
        let tangent = self.tangent.div(&self.primal)?;
        Ok(Self { primal, tangent })
    }

    /// Elementwise square root `(sqrt(x), dx / (2 * sqrt(x)))`.
    pub fn sqrt(&self) -> FireResult<Self> {
        let primal = self.primal.sqrt()?;
        let two = scalar_like(2.0, &primal)?;
        let tangent = self.tangent.div(&primal.mul(&two)?)?;
        Ok(Self { primal, tangent })
    }

    /// Elementwise reciprocal square root `(rsqrt(x), -0.5 * rsqrt(x)^3 * dx)`.
    pub fn rsqrt(&self) -> FireResult<Self> {
        let primal = self.primal.rsqrt()?;
        let neg_half = scalar_like(-0.5, &primal)?;
        let p3 = primal.mul(&primal)?.mul(&primal)?;
        let tangent = p3.mul(&neg_half)?.mul(&self.tangent)?;
        Ok(Self { primal, tangent })
    }

    /// Elementwise absolute value `(|x|, sign(x) * dx)` with 0 subgradient at 0 and NaN propagation.
    pub fn abs(&self) -> FireResult<Self> {
        let primal = self.primal.abs()?;
        let pos = self.primal.gt_scalar(0.0)?;
        let neg = self.primal.lt_scalar(0.0)?;
        let zero = Tensor::zeros_like(&self.tangent)?;
        let neg_t = self.tangent.neg()?;
        let signed = Tensor::where_cond(
            &pos,
            &self.tangent,
            &Tensor::where_cond(&neg, &neg_t, &zero)?,
        )?;
        let nan_t = Tensor::full_like(&self.tangent, f64::NAN)?;
        let tangent = Tensor::where_cond(&self.primal.isnan()?, &nan_t, &signed)?;
        Ok(Self { primal, tangent })
    }

    /// Elementwise square `(x^2, 2 * x * dx)`.
    pub fn square(&self) -> FireResult<Self> {
        let primal = self.primal.square()?;
        let two = scalar_like(2.0, &self.primal)?;
        let tangent = self.primal.mul(&two)?.mul(&self.tangent)?;
        Ok(Self { primal, tangent })
    }

    /// Elementwise hyperbolic tangent `(tanh(x), (1 - tanh(x)^2) * dx)`.
    pub fn tanh(&self) -> FireResult<Self> {
        let primal = self.primal.tanh()?;
        let one = scalar_like(1.0, &primal)?;
        let tangent = one.sub(&primal.square()?)?.mul(&self.tangent)?;
        Ok(Self { primal, tangent })
    }

    /// Elementwise logistic sigmoid `(s, s * (1 - s) * dx)`.
    pub fn sigmoid(&self) -> FireResult<Self> {
        let primal = self.primal.sigmoid()?;
        let one = scalar_like(1.0, &primal)?;
        let tangent = primal.mul(&one.sub(&primal)?)?.mul(&self.tangent)?;
        Ok(Self { primal, tangent })
    }

    /// Elementwise ReLU `(max(x, 0), (x > 0 ? dx : 0))` with NaN propagation.
    pub fn relu(&self) -> FireResult<Self> {
        let primal = self.primal.relu()?;
        let pos = self.primal.gt_scalar(0.0)?;
        let zero = Tensor::zeros_like(&self.tangent)?;
        let gated = Tensor::where_cond(&pos, &self.tangent, &zero)?;
        let nan_t = Tensor::full_like(&self.tangent, f64::NAN)?;
        let tangent = Tensor::where_cond(&self.primal.isnan()?, &nan_t, &gated)?;
        Ok(Self { primal, tangent })
    }

    /// Elementwise SiLU `(x * sigmoid(x), sigmoid(x) * (1 + x * (1 - sigmoid(x))) * dx)`.
    pub fn silu(&self) -> FireResult<Self> {
        let primal = self.primal.silu()?;
        let s = self.primal.sigmoid()?;
        let one = scalar_like(1.0, &self.primal)?;
        let deriv = s.mul(&one.add(&self.primal.mul(&one.sub(&s)?)?)?)?;
        let tangent = deriv.mul(&self.tangent)?;
        Ok(Self { primal, tangent })
    }

    /// Elementwise exact GELU matching `Tensor::gelu` (`0.5 * x * (1 + erf(x / sqrt(2)))`).
    pub fn gelu(&self) -> FireResult<Self> {
        const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;
        let primal = self.primal.gelu()?;
        let inv_sqrt2 = scalar_like(std::f64::consts::FRAC_1_SQRT_2, &self.primal)?;
        let half = scalar_like(0.5, &self.primal)?;
        let neg_half = scalar_like(-0.5, &self.primal)?;
        let one = scalar_like(1.0, &self.primal)?;
        let inv_sqrt_2pi = scalar_like(INV_SQRT_2PI, &self.primal)?;
        let cdf = half.mul(&one.add(&self.primal.mul(&inv_sqrt2)?.erf()?)?)?;
        let is_inf = self.primal.isinf()?;
        let safe_x = self.primal.masked_fill(&is_inf, 0.0)?;
        let pdf = safe_x.square()?.mul(&neg_half)?.exp()?.mul(&inv_sqrt_2pi)?;
        let x_pdf = safe_x.mul(&pdf)?.masked_fill(&is_inf, 0.0)?;
        let tangent = cdf.add(&x_pdf)?.mul(&self.tangent)?;
        Ok(Self { primal, tangent })
    }

    /// Elementwise Gauss error function `(erf(x), (2 / sqrt(pi)) * exp(-x^2) * dx)`.
    pub fn erf(&self) -> FireResult<Self> {
        let primal = self.primal.erf()?;
        let coeff = scalar_like(std::f64::consts::FRAC_2_SQRT_PI, &self.primal)?;
        let deriv = coeff.mul(&self.primal.square()?.neg()?.exp()?)?;
        let tangent = deriv.mul(&self.tangent)?;
        Ok(Self { primal, tangent })
    }

    /// Elementwise reciprocal `(1 / x, -dx / x^2)`.
    pub fn reciprocal(&self) -> FireResult<Self> {
        let primal = self.primal.reciprocal()?;
        let tangent = self.tangent.neg()?.mul(&primal.square()?)?;
        Ok(Self { primal, tangent })
    }

    // ------------------------------------------------------------------------
    // Reductions & Normalizations
    // ------------------------------------------------------------------------

    /// Reduces all elements by summation into a 0-D scalar dual tensor.
    pub fn sum_all(&self) -> FireResult<Self> {
        Ok(Self {
            primal: self.primal.sum_dims(&[], false)?,
            tangent: self.tangent.sum_dims(&[], false)?,
        })
    }

    /// Sums elements along `dim`.
    pub fn sum_dim(&self, dim: isize, keepdim: bool) -> FireResult<Self> {
        Ok(Self {
            primal: self.primal.sum_dim(dim, keepdim)?,
            tangent: self.tangent.sum_dim(dim, keepdim)?,
        })
    }

    /// Reduces all elements by arithmetic mean into a 0-D scalar dual tensor.
    pub fn mean_all(&self) -> FireResult<Self> {
        Ok(Self {
            primal: self.primal.mean_dims(&[], false)?,
            tangent: self.tangent.mean_dims(&[], false)?,
        })
    }

    /// Computes arithmetic mean along `dim`.
    pub fn mean_dim(&self, dim: isize, keepdim: bool) -> FireResult<Self> {
        Ok(Self {
            primal: self.primal.mean_dim(dim, keepdim)?,
            tangent: self.tangent.mean_dim(dim, keepdim)?,
        })
    }

    /// Numerically stable softmax along `dim`: `dy = y * (dx - sum(y * dx, dim, keepdim=true))`.
    pub fn softmax(&self, dim: isize) -> FireResult<Self> {
        let primal = self.primal.softmax(dim)?;
        let dt = primal.dtype();
        let tangent_in = if self.tangent.dtype() == dt {
            self.tangent.clone()
        } else {
            self.tangent.to_dtype(dt)?
        };
        let dot = primal.mul(&tangent_in)?.sum_dim(dim, true)?;
        let tangent = primal.mul(&tangent_in.sub(&dot)?)?;
        Ok(Self { primal, tangent })
    }

    /// Numerically stable log-softmax along `dim`: `dy = dx - sum(softmax(x) * dx, dim, keepdim=true)`.
    pub fn log_softmax(&self, dim: isize) -> FireResult<Self> {
        let primal = self.primal.log_softmax(dim)?;
        let dt = primal.dtype();
        let tangent_in = if self.tangent.dtype() == dt {
            self.tangent.clone()
        } else {
            self.tangent.to_dtype(dt)?
        };
        let probs = self.primal.softmax(dim)?;
        let dot = probs.mul(&tangent_in)?.sum_dim(dim, true)?;
        let tangent = tangent_in.sub(&dot)?;
        Ok(Self { primal, tangent })
    }

    /// Root Mean Square normalization over the last dimension with affine `weight`.
    pub fn rms_norm(&self, weight: &Self, eps: f32) -> FireResult<Self> {
        self.rms_norm_opt(Some(weight), eps)
    }

    /// Root Mean Square normalization over the last dimension with optional affine `weight`.
    pub fn rms_norm_opt(&self, weight: Option<&Self>, eps: f32) -> FireResult<Self> {
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "DualTensor::rms_norm eps must be finite and >= 0, got {eps}"
            )));
        }
        let primal = self.primal.rms_norm_opt(weight.map(|w| &w.primal), eps)?;
        let dt = primal.dtype();
        if primal.numel() == 0 {
            return Ok(Self {
                primal,
                tangent: Tensor::zeros(self.dims(), dt, self.device())?,
            });
        }
        let acc_dt = match dt {
            DType::F16 | DType::BF16 => DType::F32,
            other => other,
        };
        let cast_acc = |t: &Tensor| -> FireResult<Tensor> {
            if t.dtype() == acc_dt {
                Ok(t.clone())
            } else {
                t.to_dtype(acc_dt)
            }
        };
        let x = cast_acc(&self.primal)?;
        let dx = cast_acc(&self.tangent)?;
        let eps_t = scalar_like(f64::from(eps), &x)?;
        let ms = x.square()?.mean_dim(-1, true)?;
        let inv_rms = ms.add(&eps_t)?.rsqrt()?;
        let x_hat = x.mul(&inv_rms)?;
        let proj = x_hat.mul(&dx)?.mean_dim(-1, true)?;
        let dx_hat = dx.sub(&x_hat.mul(&proj)?)?.mul(&inv_rms)?;
        let tangent_acc = match weight {
            Some(w) => dx_hat
                .mul(&cast_acc(&w.primal)?)?
                .add(&x_hat.mul(&cast_acc(&w.tangent)?)?)?,
            None => dx_hat,
        };
        let tangent = if tangent_acc.dtype() == dt {
            tangent_acc
        } else {
            tangent_acc.to_dtype(dt)?
        };
        Ok(Self { primal, tangent })
    }

    /// Layer Normalization over the last dimension with affine `weight` and `bias`.
    pub fn layer_norm(&self, weight: &Self, bias: &Self, eps: f32) -> FireResult<Self> {
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "DualTensor::layer_norm eps must be finite and >= 0, got {eps}"
            )));
        }
        let primal = self.primal.layer_norm(&weight.primal, &bias.primal, eps)?;
        let dt = primal.dtype();
        if primal.numel() == 0 {
            return Ok(Self {
                primal,
                tangent: Tensor::zeros(self.dims(), dt, self.device())?,
            });
        }
        let acc_dt = match dt {
            DType::F16 | DType::BF16 => DType::F32,
            other => other,
        };
        let cast_acc = |t: &Tensor| -> FireResult<Tensor> {
            if t.dtype() == acc_dt {
                Ok(t.clone())
            } else {
                t.to_dtype(acc_dt)
            }
        };
        let x = cast_acc(&self.primal)?;
        let dx = cast_acc(&self.tangent)?;
        let eps_t = scalar_like(f64::from(eps), &x)?;
        let mean = x.mean_dim(-1, true)?;
        let xc = x.sub(&mean)?;
        let var = xc.square()?.mean_dim(-1, true)?;
        let inv_std = var.add(&eps_t)?.rsqrt()?;
        let x_hat = xc.mul(&inv_std)?;

        let dmean = dx.mean_dim(-1, true)?;
        let dxc = dx.sub(&dmean)?;
        let proj = x_hat.mul(&dxc)?.mean_dim(-1, true)?;
        let dx_hat = dxc.sub(&x_hat.mul(&proj)?)?.mul(&inv_std)?;
        let tangent_acc = dx_hat
            .mul(&cast_acc(&weight.primal)?)?
            .add(&x_hat.mul(&cast_acc(&weight.tangent)?)?)?
            .add(&cast_acc(&bias.tangent)?)?;
        let tangent = if tangent_acc.dtype() == dt {
            tangent_acc
        } else {
            tangent_acc.to_dtype(dt)?
        };
        Ok(Self { primal, tangent })
    }

    // ------------------------------------------------------------------------
    // Shape / View Ops (Linear -> Commute Directly with Forward-Mode AD)
    // ------------------------------------------------------------------------

    /// Reshapes primal and tangent to `shape`.
    pub fn reshape(&self, shape: &[usize]) -> FireResult<Self> {
        Ok(Self {
            primal: self.primal.reshape(shape)?,
            tangent: self.tangent.reshape(shape)?,
        })
    }

    /// Swaps dimensions `dim0` and `dim1` on primal and tangent.
    pub fn transpose(&self, dim0: isize, dim1: isize) -> FireResult<Self> {
        Ok(Self {
            primal: self.primal.transpose(dim0, dim1)?,
            tangent: self.tangent.transpose(dim0, dim1)?,
        })
    }

    /// 2D matrix transpose shorthand (identity for rank <= 1).
    pub fn t(&self) -> FireResult<Self> {
        Ok(Self {
            primal: self.primal.t()?,
            tangent: self.tangent.t()?,
        })
    }

    /// Reorders dimensions according to `dims`.
    pub fn permute(&self, dims: &[usize]) -> FireResult<Self> {
        Ok(Self {
            primal: self.primal.permute(dims)?,
            tangent: self.tangent.permute(dims)?,
        })
    }

    /// Moves dimensions at `source` to positions `destination`.
    pub fn movedim(&self, source: &[isize], destination: &[isize]) -> FireResult<Self> {
        Ok(Self {
            primal: self.primal.movedim(source, destination)?,
            tangent: self.tangent.movedim(source, destination)?,
        })
    }

    /// Inserts a dimension of size `1` at `dim`.
    pub fn unsqueeze(&self, dim: isize) -> FireResult<Self> {
        Ok(Self {
            primal: self.primal.unsqueeze(dim)?,
            tangent: self.tangent.unsqueeze(dim)?,
        })
    }

    /// Removes dimension `dim` if its size is `1`.
    pub fn squeeze_dim(&self, dim: isize) -> FireResult<Self> {
        Ok(Self {
            primal: self.primal.squeeze_dim(dim)?,
            tangent: self.tangent.squeeze_dim(dim)?,
        })
    }

    /// Returns a narrowed slice along `dim` starting at `start` with length `length`.
    pub fn narrow(&self, dim: isize, start: usize, length: usize) -> FireResult<Self> {
        Ok(Self {
            primal: self.primal.narrow(dim, start, length)?,
            tangent: self.tangent.narrow(dim, start, length)?,
        })
    }

    /// Returns a strided slice along `dim` for `[start, end)` with positive `step`.
    pub fn slice(
        &self,
        dim: isize,
        start: Option<isize>,
        end: Option<isize>,
        step: usize,
    ) -> FireResult<Self> {
        Ok(Self {
            primal: self.primal.slice(dim, start, end, step)?,
            tangent: self.tangent.slice(dim, start, end, step)?,
        })
    }

    /// Selects a single `index` along `dim`, removing that axis.
    pub fn select(&self, dim: isize, index: isize) -> FireResult<Self> {
        Ok(Self {
            primal: self.primal.select(dim, index)?,
            tangent: self.tangent.select(dim, index)?,
        })
    }

    /// Flattens dimensions in `[start_dim, end_dim]` into a single axis.
    pub fn flatten(&self, start_dim: isize, end_dim: isize) -> FireResult<Self> {
        Ok(Self {
            primal: self.primal.flatten(start_dim, end_dim)?,
            tangent: self.tangent.flatten(start_dim, end_dim)?,
        })
    }

    /// Concatenates dual tensors along existing dimension `dim`.
    pub fn cat(duals: &[&Self], dim: isize) -> FireResult<Self> {
        let primals: Vec<&Tensor> = duals.iter().map(|d| &d.primal).collect();
        let tangents: Vec<&Tensor> = duals.iter().map(|d| &d.tangent).collect();
        Ok(Self {
            primal: Tensor::cat(&primals, dim)?,
            tangent: Tensor::cat(&tangents, dim)?,
        })
    }

    /// Stacks equal-shape dual tensors along newly inserted dimension `dim`.
    pub fn stack(duals: &[&Self], dim: isize) -> FireResult<Self> {
        let primals: Vec<&Tensor> = duals.iter().map(|d| &d.primal).collect();
        let tangents: Vec<&Tensor> = duals.iter().map(|d| &d.tangent).collect();
        Ok(Self {
            primal: Tensor::stack(&primals, dim)?,
            tangent: Tensor::stack(&tangents, dim)?,
        })
    }

    /// Broadcasts singleton dimensions to `shape`.
    pub fn expand(&self, shape: &[usize]) -> FireResult<Self> {
        Ok(Self {
            primal: self.primal.expand(shape)?,
            tangent: self.tangent.expand(shape)?,
        })
    }
}

fn build_dual_inputs(primals: &[Tensor], tangents: &[Tensor]) -> FireResult<Vec<DualTensor>> {
    if primals.len() != tangents.len() {
        return Err(FireError::InvalidArgument(format!(
            "jvp: primals length ({}) must match tangents length ({})",
            primals.len(),
            tangents.len()
        )));
    }
    let mut duals = Vec::with_capacity(primals.len());
    for (p, t) in primals.iter().zip(tangents) {
        duals.push(DualTensor::new(p.clone(), t.clone())?);
    }
    Ok(duals)
}

/// Computes the exact Jacobian-vector product `(f(primals), J_f(primals) @ tangents)`
/// in a single forward-mode AD pass, matching `torch.func.jvp`.
pub fn jvp<F>(f: F, primals: &[Tensor], tangents: &[Tensor]) -> FireResult<(Tensor, Tensor)>
where
    F: Fn(&[DualTensor]) -> FireResult<DualTensor>,
{
    let duals = build_dual_inputs(primals, tangents)?;
    let out = f(&duals)?;
    Ok(out.into_parts())
}

/// Multi-output variant of [`jvp`] returning `(primals_out, tangents_out)`.
pub fn jvp_multi<F>(
    f: F,
    primals: &[Tensor],
    tangents: &[Tensor],
) -> FireResult<(Vec<Tensor>, Vec<Tensor>)>
where
    F: Fn(&[DualTensor]) -> FireResult<Vec<DualTensor>>,
{
    let duals = build_dual_inputs(primals, tangents)?;
    let outs = f(&duals)?;
    let mut p_out = Vec::with_capacity(outs.len());
    let mut t_out = Vec::with_capacity(outs.len());
    for d in outs {
        p_out.push(d.primal);
        t_out.push(d.tangent);
    }
    Ok((p_out, t_out))
}
