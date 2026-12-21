//! Low-rank plus diagonal multivariate normal distribution (`LowRankMultivariateNormal`).

use std::f64::consts::TAU;

use fire_tensor::{no_grad, Tensor};
use fire_types::{FireError, FireResult, Generator, Shape};

use crate::continuous::Distribution;
use crate::discrete_mv::{cholesky_lower, solve_lower_triangular};
use crate::special::{
    extended_shape, randn_tensor, scalar_like, validate_no_nan, validate_positive_finite,
    validate_same_float_pair,
};

/// Multivariate normal distribution with low-rank plus diagonal covariance
/// $\boldsymbol{\Sigma} = \mathbf{W}\mathbf{W}^T + \operatorname{diag}(\mathbf{d})$,
/// using the Woodbury matrix identity and matrix determinant lemma via the $R \times R$
/// capacitance matrix $\mathbf{M} = \mathbf{I}_R + \mathbf{W}^T \mathbf{D}^{-1} \mathbf{W}$,
/// matching `torch.distributions.LowRankMultivariateNormal`.
#[derive(Debug, Clone)]
pub struct LowRankMultivariateNormal {
    loc: Tensor,
    cov_factor: Tensor,
    cov_diag: Tensor,
    capacitance_tril: Option<Tensor>,
    batch_shape: Vec<usize>,
    event_shape: Vec<usize>,
    rank: usize,
}

impl LowRankMultivariateNormal {
    /// Creates a `LowRankMultivariateNormal(loc, cov_factor, cov_diag)` distribution where
    /// `loc` has shape `[..., D]`, `cov_factor` has shape `[..., D, R]`, and `cov_diag` has
    /// shape `[..., D]` with strictly positive entries.
    pub fn new(loc: Tensor, cov_factor: Tensor, cov_diag: Tensor) -> FireResult<Self> {
        validate_same_float_pair("LowRankMultivariateNormal::new", &loc, &cov_factor)?;
        validate_same_float_pair("LowRankMultivariateNormal::new", &loc, &cov_diag)?;
        if loc.rank() < 1 {
            return Err(FireError::InvalidArgument(
                "LowRankMultivariateNormal::new: `loc` must be at least 1-dimensional".into(),
            ));
        }
        if cov_factor.rank() < 2 {
            return Err(FireError::InvalidArgument(
                "LowRankMultivariateNormal::new: `cov_factor` must be at least 2-dimensional"
                    .into(),
            ));
        }
        if cov_diag.rank() < 1 {
            return Err(FireError::InvalidArgument(
                "LowRankMultivariateNormal::new: `cov_diag` must be at least 1-dimensional".into(),
            ));
        }
        let d = loc.dims()[loc.rank() - 1];
        if d == 0 {
            return Err(FireError::InvalidArgument(
                "LowRankMultivariateNormal::new: event dimension D must be >= 1".into(),
            ));
        }
        let factor_d = cov_factor.dims()[cov_factor.rank() - 2];
        let rank = cov_factor.dims()[cov_factor.rank() - 1];
        let diag_d = cov_diag.dims()[cov_diag.rank() - 1];
        if factor_d != d {
            return Err(FireError::ShapeMismatch(format!(
                "LowRankMultivariateNormal::new: cov_factor event dim {factor_d} != loc event dim {d}"
            )));
        }
        if diag_d != d {
            return Err(FireError::ShapeMismatch(format!(
                "LowRankMultivariateNormal::new: cov_diag event dim {diag_d} != loc event dim {d}"
            )));
        }

        validate_no_nan("LowRankMultivariateNormal::new", "loc", &loc)?;
        validate_no_nan("LowRankMultivariateNormal::new", "cov_factor", &cov_factor)?;
        validate_positive_finite("LowRankMultivariateNormal::new", "cov_diag", &cov_diag)?;

        let loc_batch = Shape::new(&loc.dims()[..loc.rank() - 1]);
        let factor_batch = Shape::new(&cov_factor.dims()[..cov_factor.rank() - 2]);
        let diag_batch = Shape::new(&cov_diag.dims()[..cov_diag.rank() - 1]);
        let batch = Shape::broadcast(&Shape::broadcast(&loc_batch, &factor_batch)?, &diag_batch)?;

        let mut vec_dims = batch.dims().to_vec();
        vec_dims.push(d);
        let mut factor_dims = batch.dims().to_vec();
        factor_dims.extend_from_slice(&[d, rank]);

        let loc_exp = if loc.dims() == vec_dims.as_slice() {
            loc
        } else {
            loc.expand(&vec_dims)?
        };
        let cov_diag_exp = if cov_diag.dims() == vec_dims.as_slice() {
            cov_diag
        } else {
            cov_diag.expand(&vec_dims)?
        };
        let cov_factor_exp = if cov_factor.dims() == factor_dims.as_slice() {
            cov_factor
        } else {
            cov_factor.expand(&factor_dims)?
        };

        let capacitance_tril = if rank > 0 {
            let wt_dinv = cov_factor_exp
                .transpose(-2, -1)?
                .div(&cov_diag_exp.unsqueeze(-2)?)?;
            let gram = wt_dinv.matmul(&cov_factor_exp)?;
            let eye_r = no_grad(|| {
                Tensor::eye(rank, None, cov_factor_exp.dtype(), cov_factor_exp.device())
            })?;
            let cap = gram.add(&eye_r)?;
            Some(cholesky_lower(&cap)?)
        } else {
            None
        };

        Ok(Self {
            loc: loc_exp,
            cov_factor: cov_factor_exp,
            cov_diag: cov_diag_exp,
            capacitance_tril,
            batch_shape: batch.dims().to_vec(),
            event_shape: vec![d],
            rank,
        })
    }

    /// Mean vector parameter $\boldsymbol{\mu}$.
    #[inline]
    pub fn loc(&self) -> &Tensor {
        &self.loc
    }

    /// Low-rank covariance factor $\mathbf{W}$ of shape `[..., D, R]`.
    #[inline]
    pub fn cov_factor(&self) -> &Tensor {
        &self.cov_factor
    }

    /// Diagonal covariance component $\mathbf{d} > 0$ of shape `[..., D]`.
    #[inline]
    pub fn cov_diag(&self) -> &Tensor {
        &self.cov_diag
    }

    /// Lower-triangular Cholesky factor $\mathbf{L}_M$ of the capacitance matrix
    /// $\mathbf{M} = \mathbf{I}_R + \mathbf{W}^T \mathbf{D}^{-1} \mathbf{W}$ (`None` when $R = 0$).
    #[inline]
    pub fn capacitance_tril(&self) -> Option<&Tensor> {
        self.capacitance_tril.as_ref()
    }

    /// Reconstructs the dense covariance matrix $\mathbf{W}\mathbf{W}^T + \operatorname{diag}(\mathbf{d})$.
    pub fn covariance_matrix(&self) -> FireResult<Tensor> {
        let diag_mat = self.cov_diag.diag_embed(0, -2, -1)?;
        if self.rank > 0 {
            self.cov_factor
                .matmul(&self.cov_factor.transpose(-2, -1)?)?
                .add(&diag_mat)
        } else {
            Ok(diag_mat)
        }
    }

    /// Reconstructs the dense precision matrix $\boldsymbol{\Sigma}^{-1}$ via the Woodbury identity.
    pub fn precision_matrix(&self) -> FireResult<Tensor> {
        let diag_inv = self.cov_diag.reciprocal()?.diag_embed(0, -2, -1)?;
        if let Some(cap_tril) = &self.capacitance_tril {
            let wt_dinv = self
                .cov_factor
                .transpose(-2, -1)?
                .div(&self.cov_diag.unsqueeze(-2)?)?;
            let a = solve_lower_triangular(cap_tril, &wt_dinv)?;
            diag_inv.sub(&a.transpose(-2, -1)?.matmul(&a)?)
        } else {
            Ok(diag_inv)
        }
    }

    fn log_det(&self) -> FireResult<Tensor> {
        let diag_log = self.cov_diag.log()?.sum_dim(-1, false)?;
        if let Some(cap_tril) = &self.capacitance_tril {
            let two = scalar_like(2.0, &diag_log)?;
            let cap_log = two.mul(&cap_tril.diagonal(0, -2, -1)?.log()?.sum_dim(-1, false)?)?;
            cap_log.add(&diag_log)
        } else {
            Ok(diag_log)
        }
    }
}

impl Distribution for LowRankMultivariateNormal {
    #[inline]
    fn batch_shape(&self) -> &[usize] {
        &self.batch_shape
    }

    #[inline]
    fn event_shape(&self) -> &[usize] {
        &self.event_shape
    }

    fn mean(&self) -> FireResult<Tensor> {
        Ok(self.loc.clone())
    }

    fn variance(&self) -> FireResult<Tensor> {
        if self.rank > 0 {
            self.cov_factor
                .square()?
                .sum_dim(-1, false)?
                .add(&self.cov_diag)
        } else {
            Ok(self.cov_diag.clone())
        }
    }

    fn entropy(&self) -> FireResult<Tensor> {
        let d = self.event_shape[0] as f64;
        let ld = self.log_det()?;
        let half = scalar_like(0.5, &ld)?;
        let c = scalar_like(d * (1.0 + TAU.ln()), &ld)?;
        half.mul(&c.add(&ld)?)
    }

    fn log_prob(&self, value: &Tensor) -> FireResult<Tensor> {
        validate_same_float_pair("LowRankMultivariateNormal::log_prob", &self.loc, value)?;
        let d = self.event_shape[0];
        if value.rank() < 1 || value.dims()[value.rank() - 1] != d {
            return Err(FireError::ShapeMismatch(format!(
                "LowRankMultivariateNormal::log_prob: expected trailing event dim {d}, got shape {}",
                value.shape()
            )));
        }
        let diff = value.sub(&self.loc)?;
        let term1 = diff.square()?.div(&self.cov_diag)?.sum_dim(-1, false)?;
        let mahalanobis = if let Some(cap_tril) = &self.capacitance_tril {
            let wt_dinv = self
                .cov_factor
                .transpose(-2, -1)?
                .div(&self.cov_diag.unsqueeze(-2)?)?;
            let wt_dinv_diff = wt_dinv.matmul(&diff.unsqueeze(-1)?)?;
            let solved = solve_lower_triangular(cap_tril, &wt_dinv_diff)?.squeeze_dim(-1)?;
            let term2 = solved.square()?.sum_dim(-1, false)?;
            term1.sub(&term2)?
        } else {
            term1
        };

        let ld = self.log_det()?;
        let d_log_2pi = scalar_like((d as f64) * TAU.ln(), &mahalanobis)?;
        let neg_half = scalar_like(-0.5, &mahalanobis)?;
        neg_half.mul(&d_log_2pi.add(&ld)?.add(&mahalanobis)?)
    }

    fn sample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        no_grad(|| self.rsample(sample_shape, rng))
    }

    fn rsample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        let shape = extended_shape(sample_shape, &self.batch_shape, &self.event_shape)?;
        let dtype = self.loc.dtype();
        let device = self.loc.device();
        let eps_d = randn_tensor(shape.dims(), dtype, device, rng)?;
        let diag_part = self.cov_diag.sqrt()?.mul(&eps_d)?;
        if self.rank > 0 {
            let w_shape = extended_shape(sample_shape, &self.batch_shape, &[self.rank])?;
            let eps_w = randn_tensor(w_shape.dims(), dtype, device, rng)?;
            let factor_part = self
                .cov_factor
                .matmul(&eps_w.unsqueeze(-1)?)?
                .squeeze_dim(-1)?;
            self.loc.add(&factor_part)?.add(&diag_part)
        } else {
            self.loc.add(&diag_part)
        }
    }

    #[inline]
    fn has_rsample(&self) -> bool {
        true
    }
}
