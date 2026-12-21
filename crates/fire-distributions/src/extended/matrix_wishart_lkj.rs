//! Matrix-variate extended distributions (`Wishart` and `LKJCholesky`).

use std::f64::consts::{LN_2, PI};

use fire_tensor::ops::special_windows::multigammaln;
use fire_tensor::{no_grad, Tensor};
use fire_types::{Device, FireError, FireResult, Generator, Shape};

use super::discrete_count::sample_beta_f64;
use crate::continuous::Distribution;
use crate::discrete_mv::{cholesky_lower, solve_lower_triangular};
use crate::special::{
    digamma_tensor, extended_shape, f64_vec_to_tensor, lgamma_tensor, normal_01_f64,
    sample_standard_gamma_f64, scalar_like, validate_float_tensor, validate_positive_finite,
    validate_same_float_pair,
};

/// Validates lower-triangular Cholesky matrix `[..., p, p]` with strictly positive diagonal.
fn validate_lower_cholesky_matrix(op: &str, scale_tril: &Tensor) -> FireResult<usize> {
    validate_float_tensor(op, scale_tril)?;
    let rank = scale_tril.rank();
    if rank < 2 {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: `scale_tril` must have rank >= 2, got shape {}",
            scale_tril.shape()
        )));
    }
    let rows = scale_tril.dims()[rank - 2];
    let cols = scale_tril.dims()[rank - 1];
    if rows != cols || rows == 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op}: `scale_tril` must be non-empty square [..., p, p], got shape {}",
            scale_tril.shape()
        )));
    }
    if scale_tril.device() != Device::Meta && scale_tril.numel() > 0 {
        let vals = scale_tril.to_f64_vec()?;
        for mat in vals.chunks_exact(rows * rows) {
            for i in 0..rows {
                for j in 0..rows {
                    let v = mat[i * rows + j];
                    if !v.is_finite() {
                        return Err(FireError::InvalidArgument(format!(
                            "{op}: `scale_tril` must contain only finite entries"
                        )));
                    }
                    if j > i && v != 0.0 {
                        return Err(FireError::InvalidArgument(format!(
                            "{op}: `scale_tril` must be lower-triangular (got {v} at ({i}, {j}))"
                        )));
                    }
                    if i == j && v <= 0.0 {
                        return Err(FireError::InvalidArgument(format!(
                            "{op}: `scale_tril` diagonal must be strictly positive (got {v} at ({i}, {i}))"
                        )));
                    }
                }
            }
        }
    }
    Ok(rows)
}

/// Wishart distribution $W_p(\nu, \mathbf{V})$ over $p \times p$ SPD matrices parameterized by
/// degrees of freedom `df` ($\nu > p - 1$) and lower Cholesky factor `scale_tril` ($\mathbf{L}$
/// with $\mathbf{V} = \mathbf{L}\mathbf{L}^T$).
#[derive(Debug, Clone)]
pub struct Wishart {
    df: Tensor,
    scale_tril: Tensor,
    batch_shape: Vec<usize>,
    event_shape: Vec<usize>,
}

impl Wishart {
    /// Creates a `Wishart(df, scale_tril)` distribution.
    pub fn new(df: Tensor, scale_tril: Tensor) -> FireResult<Self> {
        Self::from_scale_tril(df, scale_tril)
    }

    /// Creates a `Wishart` distribution from `df` and lower Cholesky factor `scale_tril [..., p, p]`.
    pub fn from_scale_tril(df: Tensor, scale_tril: Tensor) -> FireResult<Self> {
        validate_same_float_pair("Wishart::from_scale_tril", &df, &scale_tril)?;
        let p = validate_lower_cholesky_matrix("Wishart::from_scale_tril", &scale_tril)?;
        Self::build_broadcasted(df, scale_tril, p, "Wishart::from_scale_tril")
    }

    /// Creates a `Wishart` distribution from `df` and SPD `covariance_matrix [..., p, p]`.
    pub fn from_covariance_matrix(df: Tensor, covariance_matrix: Tensor) -> FireResult<Self> {
        validate_same_float_pair("Wishart::from_covariance_matrix", &df, &covariance_matrix)?;
        let scale_tril = cholesky_lower(&covariance_matrix)?;
        let p = scale_tril.dims()[scale_tril.rank() - 1];
        Self::build_broadcasted(df, scale_tril, p, "Wishart::from_covariance_matrix")
    }

    fn build_broadcasted(df: Tensor, scale_tril: Tensor, p: usize, op: &str) -> FireResult<Self> {
        let min_df = (p - 1) as f64;
        if df.device() != Device::Meta && df.numel() > 0 {
            let vals = df.to_f64_vec()?;
            if vals.iter().any(|&v| !v.is_finite() || v <= min_df) {
                return Err(FireError::InvalidArgument(format!(
                    "{op}: `df` must be finite and strictly greater than p - 1 ({min_df})"
                )));
            }
        }
        let tril_batch = Shape::new(&scale_tril.dims()[..scale_tril.rank() - 2]);
        let batch = Shape::broadcast(df.shape(), &tril_batch)?;
        let df_exp = if df.shape() == &batch {
            df
        } else {
            df.expand(batch.dims())?
        };
        let mut tril_dims = batch.dims().to_vec();
        tril_dims.extend_from_slice(&[p, p]);
        let tril_exp = if scale_tril.dims() == tril_dims.as_slice() {
            scale_tril
        } else {
            scale_tril.expand(&tril_dims)?
        };
        Ok(Self {
            df: df_exp,
            scale_tril: tril_exp,
            batch_shape: batch.dims().to_vec(),
            event_shape: vec![p, p],
        })
    }

    /// Degrees of freedom $\nu$.
    #[inline]
    pub fn df(&self) -> &Tensor {
        &self.df
    }

    /// Lower Cholesky factor $\mathbf{L}$ of the scale matrix $\mathbf{V} = \mathbf{L}\mathbf{L}^T$.
    #[inline]
    pub fn scale_tril(&self) -> &Tensor {
        &self.scale_tril
    }

    /// Reconstructs the scale matrix $\mathbf{V} = \mathbf{L}\mathbf{L}^T$.
    pub fn covariance_matrix(&self) -> FireResult<Tensor> {
        self.scale_tril.matmul(&self.scale_tril.transpose(-2, -1)?)
    }
}

impl Distribution for Wishart {
    #[inline]
    fn batch_shape(&self) -> &[usize] {
        &self.batch_shape
    }

    #[inline]
    fn event_shape(&self) -> &[usize] {
        &self.event_shape
    }

    fn mean(&self) -> FireResult<Tensor> {
        let v = self.covariance_matrix()?;
        self.df.unsqueeze(-1)?.unsqueeze(-1)?.mul(&v)
    }

    fn variance(&self) -> FireResult<Tensor> {
        let v = self.covariance_matrix()?;
        let diag_v = v.diagonal(0, -2, -1)?;
        let diag_outer = diag_v.unsqueeze(-1)?.mul(&diag_v.unsqueeze(-2)?)?;
        self.df
            .unsqueeze(-1)?
            .unsqueeze(-1)?
            .mul(&v.square()?.add(&diag_outer)?)
    }

    fn entropy(&self) -> FireResult<Tensor> {
        let p = self.event_shape[0];
        let pf = p as f64;
        let half = scalar_like(0.5, &self.df)?;
        let two = scalar_like(2.0, &self.df)?;
        let log_det_v = two.mul(
            &self
                .scale_tril
                .diagonal(0, -2, -1)?
                .log()?
                .sum_dim(-1, false)?,
        )?;
        let half_df = self.df.mul(&half)?;
        let mg = multigammaln(&half_df, p)?;
        let mut sum_psi = Tensor::zeros(self.df.dims(), self.df.dtype(), self.df.device())?;
        for i in 0..p {
            let shift = scalar_like(0.5 * (i as f64), &self.df)?;
            sum_psi = sum_psi.add(&digamma_tensor(&half_df.sub(&shift)?)?)?;
        }
        let c_logdet = scalar_like(0.5 * (pf + 1.0), &self.df)?;
        let c_ln2 = scalar_like(0.5 * pf * (pf + 1.0) * LN_2, &self.df)?;
        let p_plus_1 = scalar_like(pf + 1.0, &self.df)?;
        let half_p = scalar_like(0.5 * pf, &self.df)?;

        c_logdet
            .mul(&log_det_v)?
            .add(&c_ln2)?
            .add(&mg)?
            .sub(&half.mul(&self.df.sub(&p_plus_1)?)?.mul(&sum_psi)?)?
            .add(&half_p.mul(&self.df)?)
    }

    fn log_prob(&self, value: &Tensor) -> FireResult<Tensor> {
        validate_same_float_pair("Wishart::log_prob", &self.scale_tril, value)?;
        let p = self.event_shape[0];
        if value.rank() < 2
            || value.dims()[value.rank() - 2] != p
            || value.dims()[value.rank() - 1] != p
        {
            return Err(FireError::ShapeMismatch(format!(
                "Wishart::log_prob: expected trailing [{p}, {p}] event shape, got {}",
                value.shape()
            )));
        }
        let chol_x = cholesky_lower(value)?;
        let two = scalar_like(2.0, value)?;
        let half = scalar_like(0.5, value)?;
        let log_det_x = two.mul(&chol_x.diagonal(0, -2, -1)?.log()?.sum_dim(-1, false)?)?;
        let log_det_v = two.mul(
            &self
                .scale_tril
                .diagonal(0, -2, -1)?
                .log()?
                .sum_dim(-1, false)?,
        )?;
        // tr(V^{-1} X) = || L^{-1} C ||_F^2 where V = L L^T and X = C C^T.
        let solved = solve_lower_triangular(&self.scale_tril, &chol_x)?;
        let trace_term = solved.square()?.sum_dims(&[-2, -1], false)?;

        let p_plus_1 = scalar_like((p + 1) as f64, value)?;
        let half_p_ln2 = scalar_like(0.5 * (p as f64) * LN_2, value)?;
        let mg = multigammaln(&self.df.mul(&half)?, p)?;

        half.mul(&self.df.sub(&p_plus_1)?)?
            .mul(&log_det_x)?
            .sub(&half.mul(&trace_term)?)?
            .sub(&half_p_ln2.mul(&self.df)?)?
            .sub(&half.mul(&self.df)?.mul(&log_det_v)?)?
            .sub(&mg)
    }

    fn sample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        no_grad(|| self.rsample(sample_shape, rng))
    }

    fn rsample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        let shape = extended_shape(sample_shape, &self.batch_shape, &self.event_shape)?;
        let dtype = self.scale_tril.dtype();
        let device = self.scale_tril.device();
        if device == Device::Meta || shape.numel() == 0 {
            return Tensor::zeros(shape.dims(), dtype, device);
        }
        let p = self.event_shape[0];
        let batch_ext = extended_shape(sample_shape, &self.batch_shape, &[])?;
        let dfs = no_grad(|| self.df.expand(batch_ext.dims())?.to_f64_vec())?;
        let mat_elems = p * p;
        let mut a_vals = vec![0.0f64; dfs.len() * mat_elems];
        // Bartlett decomposition: A_{ii} ~ sqrt(Chi2(df - i)), A_{ij} ~ N(0, 1) for i > j.
        for (b, &nu) in dfs.iter().enumerate() {
            let mat = &mut a_vals[b * mat_elems..(b + 1) * mat_elems];
            for i in 0..p {
                let chi2 = 2.0 * sample_standard_gamma_f64(0.5 * (nu - i as f64), rng);
                mat[i * p + i] = chi2.sqrt();
                for j in 0..i {
                    mat[i * p + j] = normal_01_f64(rng);
                }
            }
        }
        let a = no_grad(|| f64_vec_to_tensor(&a_vals, shape.dims(), dtype, device))?;
        let t = self.scale_tril.matmul(&a)?;
        t.matmul(&t.transpose(-2, -1)?)
    }

    #[inline]
    fn has_rsample(&self) -> bool {
        true
    }
}

/// LKJ distribution over lower-triangular Cholesky factors of $d \times d$ correlation matrices,
/// matching `torch.distributions.LKJCholesky(dim, concentration)`.
#[derive(Debug, Clone)]
pub struct LKJCholesky {
    dim: usize,
    concentration: Tensor,
    event_shape: Vec<usize>,
}

impl LKJCholesky {
    /// Creates an `LKJCholesky(dim, concentration)` distribution (`dim >= 2`, `concentration > 0`).
    pub fn new(dim: usize, concentration: Tensor) -> FireResult<Self> {
        if dim < 2 {
            return Err(FireError::InvalidArgument(format!(
                "LKJCholesky::new: `dim` must be >= 2, got {dim}"
            )));
        }
        validate_float_tensor("LKJCholesky::new", &concentration)?;
        validate_positive_finite("LKJCholesky::new", "concentration", &concentration)?;
        Ok(Self {
            dim,
            concentration,
            event_shape: vec![dim, dim],
        })
    }

    /// Correlation matrix dimension $d$.
    #[inline]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Shape concentration parameter $\eta > 0$.
    #[inline]
    pub fn concentration(&self) -> &Tensor {
        &self.concentration
    }
}

impl Distribution for LKJCholesky {
    #[inline]
    fn batch_shape(&self) -> &[usize] {
        self.concentration.dims()
    }

    #[inline]
    fn event_shape(&self) -> &[usize] {
        &self.event_shape
    }

    fn mean(&self) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "LKJCholesky::mean is not analytically defined".into(),
        ))
    }

    fn variance(&self) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "LKJCholesky::variance is not analytically defined".into(),
        ))
    }

    fn entropy(&self) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "LKJCholesky::entropy is not analytically defined".into(),
        ))
    }

    fn log_prob(&self, value: &Tensor) -> FireResult<Tensor> {
        validate_same_float_pair("LKJCholesky::log_prob", &self.concentration, value)?;
        let d = self.dim;
        if value.rank() < 2
            || value.dims()[value.rank() - 2] != d
            || value.dims()[value.rank() - 1] != d
        {
            return Err(FireError::ShapeMismatch(format!(
                "LKJCholesky::log_prob: expected trailing [{d}, {d}] event shape, got {}",
                value.shape()
            )));
        }
        // Diagonal entries L_{1,1} .. L_{d-1, d-1}:
        let diag_tail = value.diagonal(0, -2, -1)?.narrow(-1, 1, d - 1)?;
        let log_diag = diag_tail.log()?;

        // Exponents for i = 1..d-1: (d - 1 - i) + 2 * (eta - 1).
        let order_f64: Vec<f64> = (1..d).map(|i| (d - 1 - i) as f64).collect();
        let order =
            no_grad(|| f64_vec_to_tensor(&order_f64, &[d - 1], value.dtype(), value.device()))?;
        let one = scalar_like(1.0, value)?;
        let two = scalar_like(2.0, value)?;
        let two_eta_m1 = two.mul(&self.concentration.sub(&one)?)?.unsqueeze(-1)?;
        let exps = order.add(&two_eta_m1)?;
        let unnorm = exps.mul(&log_diag)?.sum_dim(-1, false)?;

        // Exact normalizing constant:
        // log Z = (d*(d-1)/4)*ln(pi) - (d-1)*lgamma(eta + (d-1)/2) + sum_{m=0}^{d-2} lgamma(eta + m/2).
        let pi_term = scalar_like(0.25 * (d * (d - 1)) as f64 * PI.ln(), value)?;
        let dm1 = scalar_like((d - 1) as f64, value)?;
        let dm1_half = scalar_like(0.5 * ((d - 1) as f64), value)?;
        let top_lg = dm1.mul(&lgamma_tensor(&self.concentration.add(&dm1_half)?)?)?;
        let mut sum_lg = Tensor::zeros(
            self.concentration.dims(),
            self.concentration.dtype(),
            self.concentration.device(),
        )?;
        for m in 0..(d - 1) {
            let shift = scalar_like(0.5 * (m as f64), value)?;
            sum_lg = sum_lg.add(&lgamma_tensor(&self.concentration.add(&shift)?)?)?;
        }
        let log_z = pi_term.add(&sum_lg)?.sub(&top_lg)?;
        unnorm.sub(&log_z)
    }

    fn sample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        let shape = extended_shape(sample_shape, self.batch_shape(), &self.event_shape)?;
        let dtype = self.concentration.dtype();
        let device = self.concentration.device();
        if device == Device::Meta || shape.numel() == 0 {
            return Tensor::zeros(shape.dims(), dtype, device);
        }
        let d = self.dim;
        let batch_ext = extended_shape(sample_shape, self.batch_shape(), &[])?;
        let etas = no_grad(|| self.concentration.expand(batch_ext.dims())?.to_f64_vec())?;
        let mat_elems = d * d;
        let mut out = vec![0.0f64; etas.len() * mat_elems];
        let mut z_buf = vec![0.0f64; d];

        // Onion / Beta-sphere exact sampling algorithm for LKJ Cholesky factors.
        for (b, &eta) in etas.iter().enumerate() {
            let mat = &mut out[b * mat_elems..(b + 1) * mat_elems];
            mat[0] = 1.0;
            for k in 1..d {
                let a = 0.5 * (k as f64);
                let beta_b = eta + 0.5 * ((d - 1 - k) as f64);
                let y = sample_beta_f64(a, beta_b, rng);
                let radius = y.sqrt();
                let mut norm_sq = 0.0f64;
                for z in z_buf.iter_mut().take(k) {
                    let g = normal_01_f64(rng);
                    *z = g;
                    norm_sq += g * g;
                }
                let inv_norm = if norm_sq > 0.0 {
                    radius / norm_sq.sqrt()
                } else {
                    0.0
                };
                for (j, &zj) in z_buf.iter().take(k).enumerate() {
                    mat[k * d + j] = zj * inv_norm;
                }
                mat[k * d + k] = (1.0 - y).max(0.0).sqrt();
            }
        }
        no_grad(|| f64_vec_to_tensor(&out, shape.dims(), dtype, device))
    }
}
