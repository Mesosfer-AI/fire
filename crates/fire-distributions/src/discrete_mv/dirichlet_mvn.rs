//! Multivariate continuous distributions (`Dirichlet`, `MultivariateNormal`) and
//! pure-Rust differentiable Cholesky / lower-triangular linear solvers.

use std::f64::consts::PI;

use fire_tensor::autograd::reduce_grad_to_shape;
use fire_tensor::custom_fn::apply_custom_function;
use fire_tensor::{no_grad, Tensor};
use fire_types::{Device, FireError, FireResult, Generator, Shape};

use crate::continuous::Distribution;
use crate::special::{
    digamma_tensor, extended_shape, f64_vec_to_tensor, lgamma_tensor, randn_tensor,
    sample_standard_gamma_f64, scalar_like, validate_float_tensor, validate_no_nan,
    validate_positive_finite, validate_same_float_pair, xlogy_tensor,
};

/// Dirichlet distribution $\operatorname{Dir}(\boldsymbol{\alpha})$ over the $(K-1)$-simplex
/// with strictly positive concentration parameters (`rank >= 1`, last dim $K \ge 2$).
#[derive(Debug, Clone)]
pub struct Dirichlet {
    concentration: Tensor,
    batch_shape: Vec<usize>,
    event_shape: Vec<usize>,
}

impl Dirichlet {
    /// Creates a `Dirichlet(concentration)` distribution after validating `rank >= 1`,
    /// last dimension `>= 2`, and all elements strictly positive and finite.
    pub fn new(concentration: Tensor) -> FireResult<Self> {
        validate_float_tensor("Dirichlet::new", &concentration)?;
        let rank = concentration.rank();
        if rank < 1 {
            return Err(FireError::InvalidArgument(
                "Dirichlet::new: `concentration` must be at least 1-dimensional".into(),
            ));
        }
        let k = concentration.dims()[rank - 1];
        if k < 2 {
            return Err(FireError::InvalidArgument(format!(
                "Dirichlet::new: last dimension (num categories) must be >= 2, got {k}"
            )));
        }
        validate_positive_finite("Dirichlet::new", "concentration", &concentration)?;
        let batch_shape = concentration.dims()[..rank - 1].to_vec();
        let event_shape = vec![k];
        Ok(Self {
            concentration,
            batch_shape,
            event_shape,
        })
    }

    /// Concentration parameter tensor $\boldsymbol{\alpha}$.
    #[inline]
    pub fn concentration(&self) -> &Tensor {
        &self.concentration
    }
}

impl Distribution for Dirichlet {
    #[inline]
    fn batch_shape(&self) -> &[usize] {
        &self.batch_shape
    }

    #[inline]
    fn event_shape(&self) -> &[usize] {
        &self.event_shape
    }

    fn mean(&self) -> FireResult<Tensor> {
        self.concentration
            .div(&self.concentration.sum_dim(-1, true)?)
    }

    fn variance(&self) -> FireResult<Tensor> {
        let con0 = self.concentration.sum_dim(-1, true)?;
        let one = scalar_like(1.0, &con0)?;
        let numer = self.concentration.mul(&con0.sub(&self.concentration)?)?;
        let denom = con0.square()?.mul(&con0.add(&one)?)?;
        numer.div(&denom)
    }

    fn entropy(&self) -> FireResult<Tensor> {
        let k = scalar_like(self.event_shape[0] as f64, &self.concentration)?;
        let one = scalar_like(1.0, &self.concentration)?;
        let a0 = self.concentration.sum_dim(-1, false)?;
        let t1 = lgamma_tensor(&self.concentration)?.sum_dim(-1, false)?;
        let t2 = lgamma_tensor(&a0)?;
        let t3 = k.sub(&a0)?.mul(&digamma_tensor(&a0)?)?;
        let t4 = self
            .concentration
            .sub(&one)?
            .mul(&digamma_tensor(&self.concentration)?)?
            .sum_dim(-1, false)?;
        t1.sub(&t2)?.sub(&t3)?.sub(&t4)
    }

    fn log_prob(&self, value: &Tensor) -> FireResult<Tensor> {
        validate_same_float_pair("Dirichlet::log_prob", &self.concentration, value)?;
        let k = self.event_shape[0];
        if value.rank() < 1 || value.dims()[value.rank() - 1] != k {
            return Err(FireError::ShapeMismatch(format!(
                "Dirichlet::log_prob: expected trailing event dim {k}, got shape {}",
                value.shape()
            )));
        }
        let is_neg = value.lt_scalar(0.0)?;
        let any_neg = is_neg.any_dim(-1, false)?;
        let safe_x = value.masked_fill(&is_neg, 0.5)?;
        let one = scalar_like(1.0, value)?;
        let t1 = xlogy_tensor(&self.concentration.sub(&one)?, &safe_x)?.sum_dim(-1, false)?;
        let t2 = lgamma_tensor(&self.concentration.sum_dim(-1, false)?)?;
        let t3 = lgamma_tensor(&self.concentration)?.sum_dim(-1, false)?;
        let valid_lp = t1.add(&t2)?.sub(&t3)?;
        valid_lp.masked_fill(&any_neg, f64::NEG_INFINITY)
    }

    fn sample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        let shape = extended_shape(sample_shape, &self.batch_shape, &self.event_shape)?;
        let dtype = self.concentration.dtype();
        let device = self.concentration.device();
        if device == Device::Meta || shape.numel() == 0 {
            return Tensor::zeros(shape.dims(), dtype, device);
        }
        let k = self.event_shape[0];
        let alphas = no_grad(|| self.concentration.expand(shape.dims())?.to_f64_vec())?;
        let mut out = Vec::with_capacity(alphas.len());
        let mut row_buf = vec![0.0f64; k];
        for row in alphas.chunks_exact(k) {
            let mut sum = 0.0f64;
            for (dst, &a) in row_buf.iter_mut().zip(row) {
                let g = sample_standard_gamma_f64(a, rng);
                *dst = g;
                sum += g;
            }
            for &g in &row_buf {
                out.push(g / sum);
            }
        }
        no_grad(|| f64_vec_to_tensor(&out, shape.dims(), dtype, device))
    }
}

/// Computes batched lower-triangular Cholesky decomposition $A = L L^T$ in pure Rust,
/// validating symmetry, finiteness, and positive-definiteness (rejecting non-SPD matrices
/// with `FireError::InvalidArgument`) and attaching exact Murray (2016) autograd backward.
pub(crate) fn cholesky_lower(a: &Tensor) -> FireResult<Tensor> {
    validate_float_tensor("cholesky_lower", a)?;
    let rank = a.rank();
    if rank < 2 {
        return Err(FireError::InvalidArgument(format!(
            "cholesky_lower: expected rank >= 2, got shape {}",
            a.shape()
        )));
    }
    let rows = a.dims()[rank - 2];
    let cols = a.dims()[rank - 1];
    if rows != cols || rows == 0 {
        return Err(FireError::InvalidArgument(format!(
            "cholesky_lower: expected non-empty square matrix [..., k, k], got shape {}",
            a.shape()
        )));
    }
    let k = rows;
    let dtype = a.dtype();
    let device = a.device();
    if device == Device::Meta || a.numel() == 0 {
        return Tensor::zeros(a.dims(), dtype, device);
    }

    let a_vals = no_grad(|| a.to_f64_vec())?;
    let mat_elems = k * k;
    let batch = a.numel() / mat_elems;
    let mut l_vals = vec![0.0f64; a_vals.len()];

    for b in 0..batch {
        let base = b * mat_elems;
        let a_mat = &a_vals[base..base + mat_elems];
        let l_mat = &mut l_vals[base..base + mat_elems];

        for i in 0..k {
            for j in 0..k {
                let aij = a_mat[i * k + j];
                if !aij.is_finite() {
                    return Err(FireError::InvalidArgument(
                        "covariance_matrix must contain only finite entries".into(),
                    ));
                }
                if j > i {
                    let aji = a_mat[j * k + i];
                    if (aij - aji).abs() > 1e-6 + 1e-5 * aji.abs() {
                        return Err(FireError::InvalidArgument(format!(
                            "covariance_matrix is not symmetric at ({i}, {j}): {aij} vs {aji}"
                        )));
                    }
                }
            }
        }

        for i in 0..k {
            for j in 0..=i {
                let mut sum = 0.5 * (a_mat[i * k + j] + a_mat[j * k + i]);
                for m in 0..j {
                    sum -= l_mat[i * k + m] * l_mat[j * k + m];
                }
                if i == j {
                    if !sum.is_finite() || sum <= 0.0 {
                        return Err(FireError::InvalidArgument(format!(
                            "covariance_matrix is not symmetric positive-definite (pivot <= 0 at index {i})"
                        )));
                    }
                    l_mat[i * k + j] = sum.sqrt();
                } else {
                    l_mat[i * k + j] = sum / l_mat[j * k + j];
                }
            }
        }
    }

    let l_raw = no_grad(|| f64_vec_to_tensor(&l_vals, a.dims(), dtype, device))?;
    let l_saved = l_raw.clone();
    let dims_saved = a.dims().to_vec();
    apply_custom_function(
        std::slice::from_ref(a),
        l_raw,
        std::slice::from_ref(&l_saved),
        move |saved, grad_l| {
            let l_t = &saved[0];
            if grad_l.device() == Device::Meta || grad_l.numel() == 0 {
                return Ok(vec![Some(Tensor::zeros(
                    &dims_saved,
                    grad_l.dtype(),
                    grad_l.device(),
                )?)]);
            }
            let l_vec = l_t.to_f64_vec()?;
            let g_vec = grad_l.to_f64_vec()?;
            let mat_size = k * k;
            let n_batch = l_vec.len() / mat_size;
            let mut grad_a = vec![0.0f64; l_vec.len()];
            let mut p_mat = vec![0.0f64; mat_size];
            let mut y_mat = vec![0.0f64; mat_size];
            let mut s_mat = vec![0.0f64; mat_size];

            for b in 0..n_batch {
                let base = b * mat_size;
                let lm = &l_vec[base..base + mat_size];
                let gm = &g_vec[base..base + mat_size];
                let ga = &mut grad_a[base..base + mat_size];

                // 1. P = phi(L^T * tril(G)): strictly lower + 0.5 * diag
                p_mat.fill(0.0);
                for i in 0..k {
                    for j in 0..=i {
                        let mut acc = 0.0f64;
                        for m in i..k {
                            acc += lm[m * k + i] * gm[m * k + j];
                        }
                        p_mat[i * k + j] = if i == j { 0.5 * acc } else { acc };
                    }
                }

                // 2. Solve L^T * Y = P (backward substitution per column)
                y_mat.fill(0.0);
                for j in 0..k {
                    for i in (0..k).rev() {
                        let mut sum = p_mat[i * k + j];
                        for m in (i + 1)..k {
                            sum -= lm[m * k + i] * y_mat[m * k + j];
                        }
                        y_mat[i * k + j] = sum / lm[i * k + i];
                    }
                }

                // 3. Solve S * L = Y (backward substitution per row)
                s_mat.fill(0.0);
                for r in 0..k {
                    for c in (0..k).rev() {
                        let mut sum = y_mat[r * k + c];
                        for m in (c + 1)..k {
                            sum -= s_mat[r * k + m] * lm[m * k + c];
                        }
                        s_mat[r * k + c] = sum / lm[c * k + c];
                    }
                }

                // 4. Symmetrize dLoss/dA = 0.5 * (S + S^T)
                for i in 0..k {
                    for j in 0..k {
                        ga[i * k + j] = 0.5 * (s_mat[i * k + j] + s_mat[j * k + i]);
                    }
                }
            }

            let grad_tensor =
                f64_vec_to_tensor(&grad_a, &dims_saved, grad_l.dtype(), grad_l.device())?;
            Ok(vec![Some(grad_tensor)])
        },
    )
}

/// Solves batched lower-triangular systems $L X = B$ (with batch broadcasting between
/// `l [..., k, k]` and `b [..., k, m]`) with exact autograd backward wrt both `l` and `b`.
pub(crate) fn solve_lower_triangular(l: &Tensor, b: &Tensor) -> FireResult<Tensor> {
    validate_same_float_pair("solve_lower_triangular", l, b)?;
    let rl = l.rank();
    let rb = b.rank();
    if rl < 2 || rb < 2 {
        return Err(FireError::ShapeMismatch(format!(
            "solve_lower_triangular: expected rank >= 2 for both inputs, got {} and {}",
            l.shape(),
            b.shape()
        )));
    }
    let k = l.dims()[rl - 1];
    if l.dims()[rl - 2] != k || b.dims()[rb - 2] != k {
        return Err(FireError::ShapeMismatch(format!(
            "solve_lower_triangular: incompatible matrix shapes {} and {}",
            l.shape(),
            b.shape()
        )));
    }
    let m = b.dims()[rb - 1];
    let out_batch = Shape::broadcast(
        &Shape::new(&l.dims()[..rl - 2]),
        &Shape::new(&b.dims()[..rb - 2]),
    )?;
    let mut l_exp_dims = out_batch.dims().to_vec();
    l_exp_dims.extend_from_slice(&[k, k]);
    let mut out_dims = out_batch.dims().to_vec();
    out_dims.extend_from_slice(&[k, m]);
    let out_shape = Shape::try_new(&out_dims)?;

    let dtype = l.dtype();
    let device = l.device();
    if device == Device::Meta || out_shape.numel() == 0 {
        return Tensor::zeros(&out_dims, dtype, device);
    }

    let (l_vals, b_vals) = no_grad(|| -> FireResult<(Vec<f64>, Vec<f64>)> {
        let l_exp = l.expand(&l_exp_dims)?;
        let b_exp = b.expand(&out_dims)?;
        Ok((l_exp.to_f64_vec()?, b_exp.to_f64_vec()?))
    })?;

    let batch_total = out_batch.numel();
    let l_mat_elems = k * k;
    let b_mat_elems = k * m;
    let mut x_vals = vec![0.0f64; out_shape.numel()];

    for bi in 0..batch_total {
        let lm = &l_vals[bi * l_mat_elems..(bi + 1) * l_mat_elems];
        let bm = &b_vals[bi * b_mat_elems..(bi + 1) * b_mat_elems];
        let xm = &mut x_vals[bi * b_mat_elems..(bi + 1) * b_mat_elems];

        for i in 0..k {
            let diag = lm[i * k + i];
            if !diag.is_finite() || diag == 0.0 {
                return Err(FireError::InvalidArgument(format!(
                    "solve_lower_triangular: singular or non-finite diagonal at index {i}"
                )));
            }
            for col in 0..m {
                let mut sum = bm[i * m + col];
                for j in 0..i {
                    sum -= lm[i * k + j] * xm[j * m + col];
                }
                xm[i * m + col] = sum / diag;
            }
        }
    }

    let x_raw = no_grad(|| f64_vec_to_tensor(&x_vals, &out_dims, dtype, device))?;
    let x_saved = x_raw.clone();
    let l_shape = l.shape().clone();
    let b_shape = b.shape().clone();
    let l_req = l.requires_grad();
    let b_req = b.requires_grad();

    apply_custom_function(
        &[l.clone(), b.clone()],
        x_raw,
        &[l.clone(), x_saved],
        move |saved, grad_x| {
            let l_in = &saved[0];
            let x_t = &saved[1];
            let dev = grad_x.device();
            let dt = grad_x.dtype();
            if dev == Device::Meta || grad_x.numel() == 0 {
                let gl = l_req
                    .then(|| Tensor::zeros(l_shape.dims(), dt, dev))
                    .transpose()?;
                let gb = b_req
                    .then(|| Tensor::zeros(b_shape.dims(), dt, dev))
                    .transpose()?;
                return Ok(vec![gl, gb]);
            }

            // Solve L^T * dB = grad_x by backward substitution across all batches.
            let l_vec = l_in.expand(&l_exp_dims)?.to_f64_vec()?;
            let gx_vec = grad_x.to_f64_vec()?;
            let mut db_vals = vec![0.0f64; gx_vec.len()];
            for bi in 0..batch_total {
                let lm = &l_vec[bi * l_mat_elems..(bi + 1) * l_mat_elems];
                let gm = &gx_vec[bi * b_mat_elems..(bi + 1) * b_mat_elems];
                let dbm = &mut db_vals[bi * b_mat_elems..(bi + 1) * b_mat_elems];

                for i in (0..k).rev() {
                    let diag = lm[i * k + i];
                    for col in 0..m {
                        let mut sum = gm[i * m + col];
                        for j in (i + 1)..k {
                            sum -= lm[j * k + i] * dbm[j * m + col];
                        }
                        dbm[i * m + col] = sum / diag;
                    }
                }
            }
            let db_full = f64_vec_to_tensor(&db_vals, &out_dims, dt, dev)?;

            let gl = if l_req {
                let dl_full = db_full.matmul(&x_t.transpose(-2, -1)?)?.neg()?.tril(0)?;
                Some(reduce_grad_to_shape(&dl_full, &l_shape)?)
            } else {
                None
            };
            let gb = if b_req {
                Some(reduce_grad_to_shape(&db_full, &b_shape)?)
            } else {
                None
            };
            Ok(vec![gl, gb])
        },
    )
}

/// Multivariate normal distribution $\mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$
/// parameterized by `loc` ($\boldsymbol{\mu}$) and either a symmetric positive-definite
/// `covariance_matrix` ($\boldsymbol{\Sigma}$) or lower-triangular Cholesky factor
/// `scale_tril` ($\mathbf{L}$ with $\boldsymbol{\Sigma} = \mathbf{L}\mathbf{L}^T$).
#[derive(Debug, Clone)]
pub struct MultivariateNormal {
    loc: Tensor,
    scale_tril: Tensor,
    batch_shape: Vec<usize>,
    event_shape: Vec<usize>,
}

impl MultivariateNormal {
    /// Creates a `MultivariateNormal` from `loc [..., k]` and symmetric positive-definite
    /// `covariance_matrix [..., k, k]`, rejecting non-SPD matrices with `FireError::InvalidArgument`.
    pub fn from_covariance_matrix(loc: Tensor, covariance_matrix: Tensor) -> FireResult<Self> {
        validate_same_float_pair(
            "MultivariateNormal::from_covariance_matrix",
            &loc,
            &covariance_matrix,
        )?;
        Self::validate_shapes(&loc, &covariance_matrix, "covariance_matrix")?;
        validate_no_nan("MultivariateNormal::from_covariance_matrix", "loc", &loc)?;
        let scale_tril = cholesky_lower(&covariance_matrix)?;
        Self::build_broadcasted(loc, scale_tril)
    }

    /// Creates a `MultivariateNormal` from `loc [..., k]` and lower-triangular Cholesky factor
    /// `scale_tril [..., k, k]` with strictly positive diagonal entries.
    pub fn from_scale_tril(loc: Tensor, scale_tril: Tensor) -> FireResult<Self> {
        validate_same_float_pair("MultivariateNormal::from_scale_tril", &loc, &scale_tril)?;
        Self::validate_shapes(&loc, &scale_tril, "scale_tril")?;
        validate_no_nan("MultivariateNormal::from_scale_tril", "loc", &loc)?;
        Self::validate_lower_cholesky(&scale_tril)?;
        Self::build_broadcasted(loc, scale_tril)
    }

    fn validate_shapes(loc: &Tensor, mat: &Tensor, mat_name: &str) -> FireResult<()> {
        if loc.rank() < 1 {
            return Err(FireError::InvalidArgument(
                "MultivariateNormal: `loc` must be at least 1-dimensional".into(),
            ));
        }
        if mat.rank() < 2 {
            return Err(FireError::InvalidArgument(format!(
                "MultivariateNormal: `{mat_name}` must be at least 2-dimensional, got shape {}",
                mat.shape()
            )));
        }
        let k = loc.dims()[loc.rank() - 1];
        if k == 0 {
            return Err(FireError::InvalidArgument(
                "MultivariateNormal: event dimension k must be >= 1".into(),
            ));
        }
        let mr = mat.dims()[mat.rank() - 2];
        let mc = mat.dims()[mat.rank() - 1];
        if mr != mc {
            return Err(FireError::InvalidArgument(format!(
                "MultivariateNormal: `{mat_name}` must be square in its last two dims, got shape {}",
                mat.shape()
            )));
        }
        if mr != k {
            return Err(FireError::ShapeMismatch(format!(
                "MultivariateNormal: `{mat_name}` event dim {mr} does not match `loc` event dim {k}"
            )));
        }
        Ok(())
    }

    fn validate_lower_cholesky(scale_tril: &Tensor) -> FireResult<()> {
        if scale_tril.device() == Device::Meta || scale_tril.numel() == 0 {
            return Ok(());
        }
        let rank = scale_tril.rank();
        let k = scale_tril.dims()[rank - 1];
        let vals = scale_tril.to_f64_vec()?;
        for mat in vals.chunks_exact(k * k) {
            for i in 0..k {
                for j in 0..k {
                    let v = mat[i * k + j];
                    if !v.is_finite() {
                        return Err(FireError::InvalidArgument(
                            "MultivariateNormal::from_scale_tril: scale_tril must be finite".into(),
                        ));
                    }
                    if j > i && v != 0.0 {
                        return Err(FireError::InvalidArgument(format!(
                            "MultivariateNormal::from_scale_tril: scale_tril must be lower-triangular (non-zero entry {v} at ({i}, {j}))"
                        )));
                    }
                    if i == j && v <= 0.0 {
                        return Err(FireError::InvalidArgument(format!(
                            "MultivariateNormal::from_scale_tril: diagonal entries must be strictly positive, got {v} at ({i}, {i})"
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    fn build_broadcasted(loc: Tensor, scale_tril: Tensor) -> FireResult<Self> {
        let k = loc.dims()[loc.rank() - 1];
        let loc_batch = Shape::new(&loc.dims()[..loc.rank() - 1]);
        let tril_batch = Shape::new(&scale_tril.dims()[..scale_tril.rank() - 2]);
        let batch = Shape::broadcast(&loc_batch, &tril_batch)?;

        let mut loc_dims = batch.dims().to_vec();
        loc_dims.push(k);
        let mut tril_dims = batch.dims().to_vec();
        tril_dims.extend_from_slice(&[k, k]);

        let loc_exp = if loc.dims() == loc_dims.as_slice() {
            loc
        } else {
            loc.expand(&loc_dims)?
        };
        let tril_exp = if scale_tril.dims() == tril_dims.as_slice() {
            scale_tril
        } else {
            scale_tril.expand(&tril_dims)?
        };

        Ok(Self {
            loc: loc_exp,
            scale_tril: tril_exp,
            batch_shape: batch.dims().to_vec(),
            event_shape: vec![k],
        })
    }

    /// Mean vector parameter $\boldsymbol{\mu}$.
    #[inline]
    pub fn loc(&self) -> &Tensor {
        &self.loc
    }

    /// Lower-triangular Cholesky factor $\mathbf{L}$ such that $\boldsymbol{\Sigma} = \mathbf{L}\mathbf{L}^T$.
    #[inline]
    pub fn scale_tril(&self) -> &Tensor {
        &self.scale_tril
    }

    /// Reconstructs the covariance matrix $\boldsymbol{\Sigma} = \mathbf{L}\mathbf{L}^T$.
    pub fn covariance_matrix(&self) -> FireResult<Tensor> {
        self.scale_tril.matmul(&self.scale_tril.transpose(-2, -1)?)
    }
}

impl Distribution for MultivariateNormal {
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
        self.scale_tril.square()?.sum_dim(-1, false)
    }

    fn entropy(&self) -> FireResult<Tensor> {
        let k = self.event_shape[0] as f64;
        let half_log_det = self
            .scale_tril
            .diagonal(0, -2, -1)?
            .log()?
            .sum_dim(-1, false)?;
        let c = scalar_like(0.5 * k * (1.0 + (2.0 * PI).ln()), &half_log_det)?;
        c.add(&half_log_det)
    }

    fn log_prob(&self, value: &Tensor) -> FireResult<Tensor> {
        validate_same_float_pair("MultivariateNormal::log_prob", &self.loc, value)?;
        let k = self.event_shape[0];
        if value.rank() < 1 || value.dims()[value.rank() - 1] != k {
            return Err(FireError::ShapeMismatch(format!(
                "MultivariateNormal::log_prob: expected trailing event dim {k}, got shape {}",
                value.shape()
            )));
        }
        let diff = value.sub(&self.loc)?;
        let solved =
            solve_lower_triangular(&self.scale_tril, &diff.unsqueeze(-1)?)?.squeeze_dim(-1)?;
        let mahalanobis = solved.square()?.sum_dim(-1, false)?;
        let half_log_det = self
            .scale_tril
            .diagonal(0, -2, -1)?
            .log()?
            .sum_dim(-1, false)?;
        let log_2pi_k = scalar_like((k as f64) * (2.0 * PI).ln(), &mahalanobis)?;
        let neg_half = scalar_like(-0.5, &mahalanobis)?;
        neg_half
            .mul(&log_2pi_k.add(&mahalanobis)?)?
            .sub(&half_log_det)
    }

    fn sample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        no_grad(|| self.rsample(sample_shape, rng))
    }

    fn rsample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        let shape = extended_shape(sample_shape, &self.batch_shape, &self.event_shape)?;
        let eps = randn_tensor(shape.dims(), self.loc.dtype(), self.loc.device(), rng)?;
        let delta = eps
            .unsqueeze(-2)?
            .matmul(&self.scale_tril.transpose(-2, -1)?)?
            .squeeze_dim(-2)?;
        self.loc.add(&delta)
    }

    #[inline]
    fn has_rsample(&self) -> bool {
        true
    }
}
