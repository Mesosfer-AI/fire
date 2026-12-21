//! Multivariate/matrix transforms (`StickBreakingTransform`, `LowerCholeskyTransform`,
//! `PositiveDefiniteTransform`), [`ComposeTransform`], [`AnyTransform`], and constraint registries.

use fire_tensor::{no_grad, Tensor};
use fire_types::{finfo, DType, Device, FireError, FireResult, Shape};

use super::constraints_basic::{
    sum_rightmost, AbsTransform, AffineTransform, Constraint, ExpTransform, IdentityTransform,
    PowerTransform, ReshapeTransform, SigmoidTransform, SoftplusTransform, TanhTransform,
    Transform,
};
use crate::discrete_mv::cholesky_lower;
use crate::special::{f64_vec_to_tensor, scalar_like, softplus_tensor, validate_float_tensor};

/// Builds a `[n, n]` boolean mask that is `true` off the main diagonal and `false` on it.
fn off_diagonal_mask(n: usize, device: Device) -> FireResult<Tensor> {
    if device == Device::Meta {
        return Tensor::zeros(&[n, n], DType::Bool, Device::Meta);
    }
    let mut mask = vec![true; n * n];
    for i in 0..n {
        mask[i * n + i] = false;
    }
    no_grad(|| Tensor::from_bool(&mask, &[n, n], device))
}

/// Stick-breaking bijection from unconstrained $\mathbb{R}^{K-1}$ to the $K$-simplex, matching
/// PyTorch `StickBreakingTransform`:
/// $z_k = \sigma(x_k - \ln(K - 1 - k))$, $y_k = z_k \prod_{j < k}(1 - z_j)$,
/// $y_{K-1} = \prod_{j=0}^{K-2}(1 - z_j)$.
#[derive(Debug, Clone, Copy, Default)]
pub struct StickBreakingTransform;

impl StickBreakingTransform {
    /// Creates a [`StickBreakingTransform`].
    #[inline]
    pub const fn new() -> Self {
        Self
    }
}

impl Transform for StickBreakingTransform {
    fn call(&self, x: &Tensor) -> FireResult<Tensor> {
        validate_float_tensor("StickBreakingTransform::call", x)?;
        let rank = x.rank();
        if rank < 1 {
            return Err(FireError::ShapeMismatch(
                "StickBreakingTransform::call: input must have rank >= 1".into(),
            ));
        }
        let km1 = x.dims()[rank - 1];
        if km1 == 0 {
            return Err(FireError::InvalidArgument(
                "StickBreakingTransform::call: trailing dimension must be >= 1".into(),
            ));
        }
        let offsets_f64: Vec<f64> = (0..km1).map(|j| ((km1 - j) as f64).ln()).collect();
        let offsets = no_grad(|| f64_vec_to_tensor(&offsets_f64, &[km1], x.dtype(), x.device()))?;
        let info = finfo(x.dtype())?;
        let z = x
            .sub(&offsets)?
            .sigmoid()?
            .clamp(Some(info.tiny), Some(1.0 - info.eps))?;
        let one = scalar_like(1.0, x)?;
        let one_minus_z = one.sub(&z)?;

        let mut ones_dims = x.dims()[..rank - 1].to_vec();
        ones_dims.push(1);
        let ones = Tensor::ones(&ones_dims, x.dtype(), x.device())?;

        let pad_z = Tensor::cat(&[&z, &ones], -1)?;
        let pad_1mz = Tensor::cat(&[&ones, &one_minus_z], -1)?;
        let rem = pad_1mz.cumprod(-1)?;
        pad_z.mul(&rem)
    }

    fn inv(&self, y: &Tensor) -> FireResult<Tensor> {
        validate_float_tensor("StickBreakingTransform::inv", y)?;
        let rank = y.rank();
        if rank < 1 {
            return Err(FireError::ShapeMismatch(
                "StickBreakingTransform::inv: input must have rank >= 1".into(),
            ));
        }
        let k = y.dims()[rank - 1];
        if k < 2 {
            return Err(FireError::InvalidArgument(format!(
                "StickBreakingTransform::inv: simplex dimension must be >= 2, got {k}"
            )));
        }
        let km1 = k - 1;
        let info = finfo(y.dtype())?;
        let y_crop = y.narrow(-1, 0, km1)?;
        // Reverse cumulative tail sums: rem_after[j] = sum_{m=j+1}^{K-1} y_m = prod_{m<=j}(1 - z_m).
        let rem_after = y.flip(&[-1])?.cumsum(-1)?.flip(&[-1])?.narrow(-1, 1, km1)?;
        let offsets_f64: Vec<f64> = (0..km1).map(|j| ((km1 - j) as f64).ln()).collect();
        let offsets = no_grad(|| f64_vec_to_tensor(&offsets_f64, &[km1], y.dtype(), y.device()))?;
        let z_logit = y_crop
            .clamp(Some(info.tiny), None)?
            .log()?
            .sub(&rem_after.clamp(Some(info.tiny), None)?.log()?)?;
        z_logit.add(&offsets)
    }

    fn log_abs_det_jacobian(&self, x: &Tensor, _y: &Tensor) -> FireResult<Tensor> {
        validate_float_tensor("StickBreakingTransform::log_abs_det_jacobian", x)?;
        let rank = x.rank();
        if rank < 1 {
            return Err(FireError::ShapeMismatch(
                "StickBreakingTransform::log_abs_det_jacobian: input must have rank >= 1".into(),
            ));
        }
        let km1 = x.dims()[rank - 1];
        if km1 == 0 {
            return Err(FireError::InvalidArgument(
                "StickBreakingTransform::log_abs_det_jacobian: trailing dimension must be >= 1"
                    .into(),
            ));
        }
        // Let u_j = x_j - ln(K - 1 - j). Since dy_j/dx_j = z_j(1 - z_j) prod_{m<j}(1 - z_m),
        // log |det J| = sum_{j=0}^{K-2} [ -softplus(-u_j) - (K - 1 - j) * softplus(u_j) ].
        let weights_f64: Vec<f64> = (0..km1).map(|j| (km1 - j) as f64).collect();
        let offsets_f64: Vec<f64> = weights_f64.iter().map(|&w| w.ln()).collect();
        let weights = no_grad(|| f64_vec_to_tensor(&weights_f64, &[km1], x.dtype(), x.device()))?;
        let offsets = no_grad(|| f64_vec_to_tensor(&offsets_f64, &[km1], x.dtype(), x.device()))?;
        let u = x.sub(&offsets)?;
        let term = softplus_tensor(&u.neg()?)?
            .neg()?
            .sub(&weights.mul(&softplus_tensor(&u)?)?)?;
        term.sum_dim(-1, false)
    }

    #[inline]
    fn domain_event_dim(&self) -> usize {
        1
    }

    #[inline]
    fn codomain_event_dim(&self) -> usize {
        1
    }
}

/// Maps unconstrained square matrices `[..., N, N]` to lower-triangular Cholesky factors with
/// positive diagonal $\exp(\operatorname{diag}(x))$ and $\ln|\det J| = \sum_i x_{ii}$.
#[derive(Debug, Clone, Copy, Default)]
pub struct LowerCholeskyTransform;

impl LowerCholeskyTransform {
    /// Creates a [`LowerCholeskyTransform`].
    #[inline]
    pub const fn new() -> Self {
        Self
    }

    fn validate_square(t: &Tensor, op: &str) -> FireResult<usize> {
        validate_float_tensor(op, t)?;
        let rank = t.rank();
        if rank < 2 {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: expected rank >= 2, got shape {}",
                t.shape()
            )));
        }
        let rows = t.dims()[rank - 2];
        let cols = t.dims()[rank - 1];
        if rows != cols {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: expected square trailing matrix [..., N, N], got shape {}",
                t.shape()
            )));
        }
        Ok(rows)
    }
}

impl Transform for LowerCholeskyTransform {
    fn call(&self, x: &Tensor) -> FireResult<Tensor> {
        let n = Self::validate_square(x, "LowerCholeskyTransform::call")?;
        if n == 0 {
            return Ok(x.clone());
        }
        let not_eye = off_diagonal_mask(n, x.device())?;
        let lower = x.tril(-1)?;
        let safe_diag_x = x.masked_fill(&not_eye, 0.0)?;
        let exp_diag = safe_diag_x.exp()?.masked_fill(&not_eye, 0.0)?;
        lower.add(&exp_diag)
    }

    fn inv(&self, y: &Tensor) -> FireResult<Tensor> {
        let n = Self::validate_square(y, "LowerCholeskyTransform::inv")?;
        if n == 0 {
            return Ok(y.clone());
        }
        let not_eye = off_diagonal_mask(n, y.device())?;
        let lower = y.tril(-1)?;
        let safe_diag_y = y.masked_fill(&not_eye, 1.0)?;
        let log_diag = safe_diag_y.log()?.masked_fill(&not_eye, 0.0)?;
        lower.add(&log_diag)
    }

    fn log_abs_det_jacobian(&self, x: &Tensor, _y: &Tensor) -> FireResult<Tensor> {
        let n = Self::validate_square(x, "LowerCholeskyTransform::log_abs_det_jacobian")?;
        let batch_dims = &x.dims()[..x.rank() - 2];
        if n == 0 {
            return Tensor::zeros(batch_dims, x.dtype(), x.device());
        }
        x.diagonal(0, -2, -1)?.sum_dim(-1, false)
    }

    #[inline]
    fn domain_event_dim(&self) -> usize {
        2
    }

    #[inline]
    fn codomain_event_dim(&self) -> usize {
        2
    }
}

/// Maps unconstrained square matrices `[..., N, N]` to symmetric positive-definite matrices
/// $Y = L L^T$ where $L = \operatorname{LowerCholeskyTransform}(X)$, matching
/// `torch.distributions.transforms.PositiveDefiniteTransform`.
#[derive(Debug, Clone, Copy, Default)]
pub struct PositiveDefiniteTransform;

impl PositiveDefiniteTransform {
    /// Creates a [`PositiveDefiniteTransform`].
    #[inline]
    pub const fn new() -> Self {
        Self
    }
}

impl Transform for PositiveDefiniteTransform {
    fn call(&self, x: &Tensor) -> FireResult<Tensor> {
        let n = LowerCholeskyTransform::validate_square(x, "PositiveDefiniteTransform::call")?;
        if n == 0 {
            return Ok(x.clone());
        }
        let l = LowerCholeskyTransform.call(x)?;
        l.matmul(&l.transpose(-2, -1)?)
    }

    fn inv(&self, y: &Tensor) -> FireResult<Tensor> {
        let n = LowerCholeskyTransform::validate_square(y, "PositiveDefiniteTransform::inv")?;
        if n == 0 {
            return Ok(y.clone());
        }
        let l = cholesky_lower(y)?;
        LowerCholeskyTransform.inv(&l)
    }

    fn log_abs_det_jacobian(&self, _x: &Tensor, _y: &Tensor) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "PositiveDefiniteTransform is not bijective; log_abs_det_jacobian is undefined".into(),
        ))
    }

    #[inline]
    fn domain_event_dim(&self) -> usize {
        2
    }

    #[inline]
    fn codomain_event_dim(&self) -> usize {
        2
    }

    #[inline]
    fn sign(&self) -> Option<f64> {
        None
    }

    #[inline]
    fn bijective(&self) -> bool {
        false
    }
}

/// Composition of an ordered sequence of transforms $f_{m-1} \circ \dots \circ f_0$.
#[derive(Debug, Clone)]
pub struct ComposeTransform {
    /// Ordered sequence of transforms applied left-to-right in [`Self::call`].
    pub parts: Vec<AnyTransform>,
}

impl ComposeTransform {
    /// Creates a [`ComposeTransform`] from a sequence of transforms.
    #[inline]
    pub fn new(parts: Vec<AnyTransform>) -> Self {
        Self { parts }
    }
}

impl Transform for ComposeTransform {
    fn call(&self, x: &Tensor) -> FireResult<Tensor> {
        let mut cur = x.clone();
        for part in &self.parts {
            cur = part.call(&cur)?;
        }
        Ok(cur)
    }

    fn inv(&self, y: &Tensor) -> FireResult<Tensor> {
        let mut cur = y.clone();
        for part in self.parts.iter().rev() {
            cur = part.inv(&cur)?;
        }
        Ok(cur)
    }

    fn log_abs_det_jacobian(&self, x: &Tensor, y: &Tensor) -> FireResult<Tensor> {
        validate_float_tensor("ComposeTransform::log_abs_det_jacobian", x)?;
        if self.parts.is_empty() {
            return Tensor::zeros_like(x);
        }
        let m = self.parts.len();
        let mut xs = Vec::with_capacity(m + 1);
        xs.push(x.clone());
        for part in &self.parts[..m - 1] {
            let next = part.call(&xs[xs.len() - 1])?;
            xs.push(next);
        }
        xs.push(y.clone());

        let mut event_dim = self.domain_event_dim();
        let mut total: Option<Tensor> = None;
        for (k, part) in self.parts.iter().enumerate() {
            let term = part.log_abs_det_jacobian(&xs[k], &xs[k + 1])?;
            let extra = event_dim.saturating_sub(part.domain_event_dim());
            let reduced = sum_rightmost(&term, extra)?;
            total = match total {
                Some(acc) => Some(acc.add(&reduced)?),
                None => Some(reduced),
            };
            event_dim =
                (event_dim + part.codomain_event_dim()).saturating_sub(part.domain_event_dim());
        }
        match total {
            Some(res) => Ok(res),
            None => Tensor::zeros_like(x),
        }
    }

    fn domain_event_dim(&self) -> usize {
        let mut event_dim = 0usize;
        for part in self.parts.iter().rev() {
            event_dim =
                part.domain_event_dim() + event_dim.saturating_sub(part.codomain_event_dim());
        }
        event_dim
    }

    fn codomain_event_dim(&self) -> usize {
        let mut event_dim = 0usize;
        for part in &self.parts {
            event_dim =
                part.codomain_event_dim() + event_dim.saturating_sub(part.domain_event_dim());
        }
        event_dim
    }

    fn sign(&self) -> Option<f64> {
        let mut s = 1.0f64;
        for part in &self.parts {
            s *= part.sign()?;
        }
        Some(s)
    }

    fn bijective(&self) -> bool {
        self.parts.iter().all(Transform::bijective)
    }
}

/// Runtime-dispatched transform enum covering all built-in transforms.
#[derive(Debug, Clone)]
pub enum AnyTransform {
    Identity(IdentityTransform),
    Affine(AffineTransform),
    Exp(ExpTransform),
    Power(PowerTransform),
    Sigmoid(SigmoidTransform),
    Tanh(TanhTransform),
    Softplus(SoftplusTransform),
    Abs(AbsTransform),
    Reshape(ReshapeTransform),
    StickBreaking(StickBreakingTransform),
    LowerCholesky(LowerCholeskyTransform),
    PositiveDefinite(PositiveDefiniteTransform),
    Compose(ComposeTransform),
}

impl From<IdentityTransform> for AnyTransform {
    fn from(t: IdentityTransform) -> Self {
        Self::Identity(t)
    }
}
impl From<AffineTransform> for AnyTransform {
    fn from(t: AffineTransform) -> Self {
        Self::Affine(t)
    }
}
impl From<ExpTransform> for AnyTransform {
    fn from(t: ExpTransform) -> Self {
        Self::Exp(t)
    }
}
impl From<PowerTransform> for AnyTransform {
    fn from(t: PowerTransform) -> Self {
        Self::Power(t)
    }
}
impl From<SigmoidTransform> for AnyTransform {
    fn from(t: SigmoidTransform) -> Self {
        Self::Sigmoid(t)
    }
}
impl From<TanhTransform> for AnyTransform {
    fn from(t: TanhTransform) -> Self {
        Self::Tanh(t)
    }
}
impl From<SoftplusTransform> for AnyTransform {
    fn from(t: SoftplusTransform) -> Self {
        Self::Softplus(t)
    }
}
impl From<AbsTransform> for AnyTransform {
    fn from(t: AbsTransform) -> Self {
        Self::Abs(t)
    }
}
impl From<ReshapeTransform> for AnyTransform {
    fn from(t: ReshapeTransform) -> Self {
        Self::Reshape(t)
    }
}
impl From<StickBreakingTransform> for AnyTransform {
    fn from(t: StickBreakingTransform) -> Self {
        Self::StickBreaking(t)
    }
}
impl From<LowerCholeskyTransform> for AnyTransform {
    fn from(t: LowerCholeskyTransform) -> Self {
        Self::LowerCholesky(t)
    }
}
impl From<PositiveDefiniteTransform> for AnyTransform {
    fn from(t: PositiveDefiniteTransform) -> Self {
        Self::PositiveDefinite(t)
    }
}
impl From<ComposeTransform> for AnyTransform {
    fn from(t: ComposeTransform) -> Self {
        Self::Compose(t)
    }
}

impl AnyTransform {
    /// Propagates a full tensor shape `[...batch, ...event]` forward through this transform,
    /// matching `torch.distributions.transforms.Transform.forward_shape`.
    pub(super) fn forward_shape(&self, shape: &[usize]) -> FireResult<Vec<usize>> {
        match self {
            Self::Identity(_)
            | Self::Exp(_)
            | Self::Sigmoid(_)
            | Self::Tanh(_)
            | Self::Softplus(_)
            | Self::Abs(_)
            | Self::LowerCholesky(_)
            | Self::PositiveDefinite(_) => Ok(shape.to_vec()),
            Self::Affine(a) => {
                let p = Shape::broadcast(a.loc.shape(), a.scale.shape())?;
                Ok(Shape::broadcast(&Shape::new(shape), &p)?.dims().to_vec())
            }
            Self::Power(p) => Ok(Shape::broadcast(&Shape::new(shape), p.exponent.shape())?
                .dims()
                .to_vec()),
            Self::Reshape(r) => {
                let tail_len = r.in_shape.len();
                if shape.len() < tail_len
                    || &shape[shape.len() - tail_len..] != r.in_shape.as_slice()
                {
                    return Err(FireError::ShapeMismatch(format!(
                        "ReshapeTransform: expected trailing shape {:?}, got {shape:?}",
                        r.in_shape
                    )));
                }
                let mut out = shape[..shape.len() - tail_len].to_vec();
                out.extend_from_slice(&r.out_shape);
                Ok(out)
            }
            Self::StickBreaking(_) => {
                if shape.is_empty() {
                    return Err(FireError::ShapeMismatch(
                        "StickBreakingTransform: expected at least 1 event dim".into(),
                    ));
                }
                let mut out = shape.to_vec();
                let last_idx = out.len() - 1;
                if out[last_idx] == 0 {
                    return Err(FireError::InvalidArgument(
                        "StickBreakingTransform: input event dim must be >= 1".into(),
                    ));
                }
                out[last_idx] += 1;
                Ok(out)
            }
            Self::Compose(c) => {
                let mut cur = shape.to_vec();
                for part in &c.parts {
                    cur = part.forward_shape(&cur)?;
                }
                Ok(cur)
            }
        }
    }

    /// Propagates a full tensor shape `[...batch, ...event]` backward through this transform,
    /// matching `torch.distributions.transforms.Transform.inverse_shape`.
    pub(super) fn inverse_shape(&self, shape: &[usize]) -> FireResult<Vec<usize>> {
        match self {
            Self::Identity(_)
            | Self::Exp(_)
            | Self::Sigmoid(_)
            | Self::Tanh(_)
            | Self::Softplus(_)
            | Self::Abs(_)
            | Self::LowerCholesky(_)
            | Self::PositiveDefinite(_) => Ok(shape.to_vec()),
            Self::Affine(a) => {
                let p = Shape::broadcast(a.loc.shape(), a.scale.shape())?;
                Ok(Shape::broadcast(&Shape::new(shape), &p)?.dims().to_vec())
            }
            Self::Power(p) => Ok(Shape::broadcast(&Shape::new(shape), p.exponent.shape())?
                .dims()
                .to_vec()),
            Self::Reshape(r) => {
                let tail_len = r.out_shape.len();
                if shape.len() < tail_len
                    || &shape[shape.len() - tail_len..] != r.out_shape.as_slice()
                {
                    return Err(FireError::ShapeMismatch(format!(
                        "ReshapeTransform: expected trailing shape {:?}, got {shape:?}",
                        r.out_shape
                    )));
                }
                let mut out = shape[..shape.len() - tail_len].to_vec();
                out.extend_from_slice(&r.in_shape);
                Ok(out)
            }
            Self::StickBreaking(_) => {
                if shape.is_empty() {
                    return Err(FireError::ShapeMismatch(
                        "StickBreakingTransform: expected at least 1 event dim".into(),
                    ));
                }
                let mut out = shape.to_vec();
                let last_idx = out.len() - 1;
                if out[last_idx] < 2 {
                    return Err(FireError::InvalidArgument(format!(
                        "StickBreakingTransform: simplex event dim must be >= 2, got {}",
                        out[last_idx]
                    )));
                }
                out[last_idx] -= 1;
                Ok(out)
            }
            Self::Compose(c) => {
                let mut cur = shape.to_vec();
                for part in c.parts.iter().rev() {
                    cur = part.inverse_shape(&cur)?;
                }
                Ok(cur)
            }
        }
    }
}

impl Transform for AnyTransform {
    fn call(&self, x: &Tensor) -> FireResult<Tensor> {
        match self {
            Self::Identity(t) => t.call(x),
            Self::Affine(t) => t.call(x),
            Self::Exp(t) => t.call(x),
            Self::Power(t) => t.call(x),
            Self::Sigmoid(t) => t.call(x),
            Self::Tanh(t) => t.call(x),
            Self::Softplus(t) => t.call(x),
            Self::Abs(t) => t.call(x),
            Self::Reshape(t) => t.call(x),
            Self::StickBreaking(t) => t.call(x),
            Self::LowerCholesky(t) => t.call(x),
            Self::PositiveDefinite(t) => t.call(x),
            Self::Compose(t) => t.call(x),
        }
    }

    fn inv(&self, y: &Tensor) -> FireResult<Tensor> {
        match self {
            Self::Identity(t) => t.inv(y),
            Self::Affine(t) => t.inv(y),
            Self::Exp(t) => t.inv(y),
            Self::Power(t) => t.inv(y),
            Self::Sigmoid(t) => t.inv(y),
            Self::Tanh(t) => t.inv(y),
            Self::Softplus(t) => t.inv(y),
            Self::Abs(t) => t.inv(y),
            Self::Reshape(t) => t.inv(y),
            Self::StickBreaking(t) => t.inv(y),
            Self::LowerCholesky(t) => t.inv(y),
            Self::PositiveDefinite(t) => t.inv(y),
            Self::Compose(t) => t.inv(y),
        }
    }

    fn log_abs_det_jacobian(&self, x: &Tensor, y: &Tensor) -> FireResult<Tensor> {
        match self {
            Self::Identity(t) => t.log_abs_det_jacobian(x, y),
            Self::Affine(t) => t.log_abs_det_jacobian(x, y),
            Self::Exp(t) => t.log_abs_det_jacobian(x, y),
            Self::Power(t) => t.log_abs_det_jacobian(x, y),
            Self::Sigmoid(t) => t.log_abs_det_jacobian(x, y),
            Self::Tanh(t) => t.log_abs_det_jacobian(x, y),
            Self::Softplus(t) => t.log_abs_det_jacobian(x, y),
            Self::Abs(t) => t.log_abs_det_jacobian(x, y),
            Self::Reshape(t) => t.log_abs_det_jacobian(x, y),
            Self::StickBreaking(t) => t.log_abs_det_jacobian(x, y),
            Self::LowerCholesky(t) => t.log_abs_det_jacobian(x, y),
            Self::PositiveDefinite(t) => t.log_abs_det_jacobian(x, y),
            Self::Compose(t) => t.log_abs_det_jacobian(x, y),
        }
    }

    fn domain_event_dim(&self) -> usize {
        match self {
            Self::Identity(t) => t.domain_event_dim(),
            Self::Affine(t) => t.domain_event_dim(),
            Self::Exp(t) => t.domain_event_dim(),
            Self::Power(t) => t.domain_event_dim(),
            Self::Sigmoid(t) => t.domain_event_dim(),
            Self::Tanh(t) => t.domain_event_dim(),
            Self::Softplus(t) => t.domain_event_dim(),
            Self::Abs(t) => t.domain_event_dim(),
            Self::Reshape(t) => t.domain_event_dim(),
            Self::StickBreaking(t) => t.domain_event_dim(),
            Self::LowerCholesky(t) => t.domain_event_dim(),
            Self::PositiveDefinite(t) => t.domain_event_dim(),
            Self::Compose(t) => t.domain_event_dim(),
        }
    }

    fn codomain_event_dim(&self) -> usize {
        match self {
            Self::Identity(t) => t.codomain_event_dim(),
            Self::Affine(t) => t.codomain_event_dim(),
            Self::Exp(t) => t.codomain_event_dim(),
            Self::Power(t) => t.codomain_event_dim(),
            Self::Sigmoid(t) => t.codomain_event_dim(),
            Self::Tanh(t) => t.codomain_event_dim(),
            Self::Softplus(t) => t.codomain_event_dim(),
            Self::Abs(t) => t.codomain_event_dim(),
            Self::Reshape(t) => t.codomain_event_dim(),
            Self::StickBreaking(t) => t.codomain_event_dim(),
            Self::LowerCholesky(t) => t.codomain_event_dim(),
            Self::PositiveDefinite(t) => t.codomain_event_dim(),
            Self::Compose(t) => t.codomain_event_dim(),
        }
    }

    fn sign(&self) -> Option<f64> {
        match self {
            Self::Identity(t) => t.sign(),
            Self::Affine(t) => t.sign(),
            Self::Exp(t) => t.sign(),
            Self::Power(t) => t.sign(),
            Self::Sigmoid(t) => t.sign(),
            Self::Tanh(t) => t.sign(),
            Self::Softplus(t) => t.sign(),
            Self::Abs(t) => t.sign(),
            Self::Reshape(t) => t.sign(),
            Self::StickBreaking(t) => t.sign(),
            Self::LowerCholesky(t) => t.sign(),
            Self::PositiveDefinite(t) => t.sign(),
            Self::Compose(t) => t.sign(),
        }
    }

    fn bijective(&self) -> bool {
        match self {
            Self::Identity(t) => t.bijective(),
            Self::Affine(t) => t.bijective(),
            Self::Exp(t) => t.bijective(),
            Self::Power(t) => t.bijective(),
            Self::Sigmoid(t) => t.bijective(),
            Self::Tanh(t) => t.bijective(),
            Self::Softplus(t) => t.bijective(),
            Self::Abs(t) => t.bijective(),
            Self::Reshape(t) => t.bijective(),
            Self::StickBreaking(t) => t.bijective(),
            Self::LowerCholesky(t) => t.bijective(),
            Self::PositiveDefinite(t) => t.bijective(),
            Self::Compose(t) => t.bijective(),
        }
    }
}

fn scalar_f64_cpu(val: f64) -> FireResult<Tensor> {
    no_grad(|| Tensor::from_f64(&[val], &[], Device::Cpu))
}

/// Returns a bijective [`AnyTransform`] mapping unconstrained real tensors onto `constraint`,
/// matching `torch.distributions.constraint_registry.biject_to`.
pub fn biject_to(constraint: &Constraint) -> FireResult<AnyTransform> {
    match constraint {
        Constraint::Real => Ok(AnyTransform::Identity(IdentityTransform)),
        Constraint::Positive => Ok(AnyTransform::Exp(ExpTransform)),
        Constraint::GreaterThan(lb) | Constraint::GreaterThanEq(lb) => {
            if !lb.is_finite() {
                return Err(FireError::InvalidArgument(format!(
                    "biject_to: lower bound must be finite, got {lb}"
                )));
            }
            let affine = AffineTransform::new(scalar_f64_cpu(*lb)?, scalar_f64_cpu(1.0)?, 0)?;
            Ok(AnyTransform::Compose(ComposeTransform::new(vec![
                AnyTransform::Exp(ExpTransform),
                AnyTransform::Affine(affine),
            ])))
        }
        Constraint::LessThan(ub) => {
            if !ub.is_finite() {
                return Err(FireError::InvalidArgument(format!(
                    "biject_to: upper bound must be finite, got {ub}"
                )));
            }
            let affine = AffineTransform::new(scalar_f64_cpu(*ub)?, scalar_f64_cpu(-1.0)?, 0)?;
            Ok(AnyTransform::Compose(ComposeTransform::new(vec![
                AnyTransform::Exp(ExpTransform),
                AnyTransform::Affine(affine),
            ])))
        }
        Constraint::UnitInterval => Ok(AnyTransform::Sigmoid(SigmoidTransform)),
        Constraint::Interval(a, b) => {
            if !a.is_finite() || !b.is_finite() || a >= b {
                return Err(FireError::InvalidArgument(format!(
                    "biject_to: Interval requires finite a < b, got ({a}, {b})"
                )));
            }
            let affine = AffineTransform::new(scalar_f64_cpu(*a)?, scalar_f64_cpu(*b - *a)?, 0)?;
            Ok(AnyTransform::Compose(ComposeTransform::new(vec![
                AnyTransform::Sigmoid(SigmoidTransform),
                AnyTransform::Affine(affine),
            ])))
        }
        Constraint::Simplex => Ok(AnyTransform::StickBreaking(StickBreakingTransform)),
        Constraint::LowerCholesky => Ok(AnyTransform::LowerCholesky(LowerCholeskyTransform)),
        Constraint::PositiveDefinite
        | Constraint::IntegerInterval(_, _)
        | Constraint::NonNegativeInteger
        | Constraint::Boolean => Err(FireError::InvalidArgument(format!(
            "biject_to: no smooth bijection registered for constraint {constraint:?}"
        ))),
    }
}

/// Returns a differentiable [`AnyTransform`] mapping unconstrained real tensors onto `constraint`,
/// matching `torch.distributions.constraint_registry.transform_to`.
pub fn transform_to(constraint: &Constraint) -> FireResult<AnyTransform> {
    match constraint {
        Constraint::PositiveDefinite => {
            Ok(AnyTransform::PositiveDefinite(PositiveDefiniteTransform))
        }
        _ => biject_to(constraint),
    }
}
