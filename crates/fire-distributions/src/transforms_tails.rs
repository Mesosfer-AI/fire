//! Wave 12 distribution transform tails (`SoftmaxTransform`, `CorrCholeskyTransform`,
//! `CatTransform`, `StackTransform`, `CumulativeDistributionTransform`, `IndependentTransform`)
//! matching PyTorch 2.14.1 (`torch.distributions.transforms`) semantics.

use std::f64::consts::LN_2;
use std::sync::Arc;

use fire_tensor::ops::special_windows::logit;
use fire_tensor::{no_grad, Tensor};
use fire_types::{finfo, Device, FireError, FireResult, Shape};

use crate::continuous::{Distribution, Exponential, Gumbel, Laplace, Normal, Uniform};
use crate::special::{
    broadcast_float_pair, scalar_like, softplus_tensor, validate_float_tensor, validate_no_nan,
    validate_positive_finite, validate_same_float_pair,
};
use crate::transforms::{atanh_tensor, sum_rightmost, AnyTransform, Transform};

// ---------------------------------------------------------------------------
// Blanket Transform impls for Box<T> / Arc<T> (enabling dynamic composition)
// ---------------------------------------------------------------------------

impl<T: Transform + ?Sized> Transform for Box<T> {
    fn call(&self, x: &Tensor) -> FireResult<Tensor> {
        (**self).call(x)
    }

    fn inv(&self, y: &Tensor) -> FireResult<Tensor> {
        (**self).inv(y)
    }

    fn log_abs_det_jacobian(&self, x: &Tensor, y: &Tensor) -> FireResult<Tensor> {
        (**self).log_abs_det_jacobian(x, y)
    }

    fn domain_event_dim(&self) -> usize {
        (**self).domain_event_dim()
    }

    fn codomain_event_dim(&self) -> usize {
        (**self).codomain_event_dim()
    }

    fn sign(&self) -> Option<f64> {
        (**self).sign()
    }

    fn bijective(&self) -> bool {
        (**self).bijective()
    }
}

impl<T: Transform + ?Sized> Transform for Arc<T> {
    fn call(&self, x: &Tensor) -> FireResult<Tensor> {
        (**self).call(x)
    }

    fn inv(&self, y: &Tensor) -> FireResult<Tensor> {
        (**self).inv(y)
    }

    fn log_abs_det_jacobian(&self, x: &Tensor, y: &Tensor) -> FireResult<Tensor> {
        (**self).log_abs_det_jacobian(x, y)
    }

    fn domain_event_dim(&self) -> usize {
        (**self).domain_event_dim()
    }

    fn codomain_event_dim(&self) -> usize {
        (**self).codomain_event_dim()
    }

    fn sign(&self) -> Option<f64> {
        (**self).sign()
    }

    fn bijective(&self) -> bool {
        (**self).bijective()
    }
}

// ---------------------------------------------------------------------------
// Internal helpers for CorrCholeskyTransform
// ---------------------------------------------------------------------------

/// Exact integer floor square root of `n`.
fn isqrt_u128(n: u128) -> u128 {
    if n < 2 {
        return n;
    }
    let shift = (128 - n.leading_zeros()).div_ceil(2);
    let mut x = 1u128 << shift;
    loop {
        let next = (x + n / x) >> 1;
        if next >= x {
            return x;
        }
        x = next;
    }
}

/// Solves `d * (d - 1) / 2 == n` for `d >= 1`, returning `InvalidArgument` if `n` is not a
/// triangular number.
fn corr_cholesky_dim_from_len(n: usize, op: &str) -> FireResult<usize> {
    let disc = 8u128
        .checked_mul(n as u128)
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| FireError::InvalidArgument(format!("{op}: input length {n} overflows")))?;
    let s = isqrt_u128(disc);
    let d_u128 = s.div_ceil(2);
    let d = usize::try_from(d_u128).map_err(|_| {
        FireError::InvalidArgument(format!("{op}: inferred matrix dimension overflows usize"))
    })?;
    let valid = d >= 1 && d.checked_mul(d - 1).map(|p| p / 2) == Some(n);
    if !valid {
        return Err(FireError::InvalidArgument(format!(
            "{op}: trailing length {n} is not of the form D*(D-1)/2"
        )));
    }
    Ok(d)
}

/// Collects row-major flat indices `(i * d + j)` of the lower triangle `j <= i + diag`.
fn tril_flat_indices(d: usize, diag: isize) -> Vec<i64> {
    let mut indices = Vec::new();
    for i in 0..d {
        let i_signed = i as isize;
        for j in 0..d {
            if (j as isize) <= i_signed + diag {
                indices.push((i * d + j) as i64);
            }
        }
    }
    indices
}

/// Unpacks a `[..., N]` vector into the lower triangle (`j <= i + diag`) of a `[..., D, D]`
/// matrix in row-major order, preserving autograd via `scatter_add`.
fn vec_to_tril_matrix(vec: &Tensor, d: usize, diag: isize) -> FireResult<Tensor> {
    let rank = vec.rank();
    let batch = &vec.dims()[..rank - 1];
    let mut mat_dims = Vec::with_capacity(batch.len() + 2);
    mat_dims.extend_from_slice(batch);
    mat_dims.extend_from_slice(&[d, d]);

    let idx_1d = tril_flat_indices(d, diag);
    let n = idx_1d.len();
    if vec.dims()[rank - 1] != n {
        return Err(FireError::ShapeMismatch(format!(
            "vec_to_tril_matrix: expected trailing length {n} for D={d}, diag={diag}, got {}",
            vec.shape()
        )));
    }
    if vec.device() == Device::Meta || n == 0 || vec.numel() == 0 {
        return Tensor::zeros(&mat_dims, vec.dtype(), vec.device());
    }

    let mut idx_view = vec![1usize; batch.len()];
    idx_view.push(n);
    let idx_exp =
        no_grad(|| Tensor::from_i64(&idx_1d, &idx_view, vec.device())?.expand(vec.dims()))?;

    let mut flat_dims = Vec::with_capacity(batch.len() + 1);
    flat_dims.extend_from_slice(batch);
    flat_dims.push(d * d);
    let zeros = Tensor::zeros(&flat_dims, vec.dtype(), vec.device())?;
    zeros.scatter_add(-1, &idx_exp, vec)?.reshape(&mat_dims)
}

/// Packs the lower triangle (`j <= i + diag`) of a `[..., D, D]` matrix into a `[..., M]` vector
/// in row-major order, preserving autograd via `gather`.
fn tril_matrix_to_vec(mat: &Tensor, diag: isize) -> FireResult<Tensor> {
    let rank = mat.rank();
    let d = mat.dims()[rank - 1];
    let batch = &mat.dims()[..rank - 2];

    let idx_1d = tril_flat_indices(d, diag);
    let m = idx_1d.len();
    let mut out_dims = Vec::with_capacity(batch.len() + 1);
    out_dims.extend_from_slice(batch);
    out_dims.push(m);
    if mat.device() == Device::Meta || m == 0 || mat.numel() == 0 {
        return Tensor::zeros(&out_dims, mat.dtype(), mat.device());
    }

    let mut flat_dims = Vec::with_capacity(batch.len() + 1);
    flat_dims.extend_from_slice(batch);
    flat_dims.push(d * d);
    let flat = mat.reshape(&flat_dims)?;

    let mut idx_view = vec![1usize; batch.len()];
    idx_view.push(m);
    let idx_exp =
        no_grad(|| Tensor::from_i64(&idx_1d, &idx_view, mat.device())?.expand(&out_dims))?;
    flat.gather(-1, &idx_exp)
}

// ---------------------------------------------------------------------------
// 1. SoftmaxTransform
// ---------------------------------------------------------------------------

/// Non-bijective softmax transform from unconstrained $\mathbb{R}^K$ onto the probability simplex
/// via $y = \operatorname{softmax}(x, \text{dim}=-1)$ with right-inverse $f^{-1}(y) = \ln(y)$,
/// matching `torch.distributions.transforms.SoftmaxTransform`.
#[derive(Debug, Clone, Copy, Default)]
pub struct SoftmaxTransform;

impl SoftmaxTransform {
    /// Creates a [`SoftmaxTransform`].
    #[inline]
    pub const fn new() -> Self {
        Self
    }
}

impl Transform for SoftmaxTransform {
    fn call(&self, x: &Tensor) -> FireResult<Tensor> {
        validate_float_tensor("SoftmaxTransform::call", x)?;
        if x.rank() < 1 {
            return Err(FireError::ShapeMismatch(format!(
                "SoftmaxTransform::call: expected rank >= 1, got shape {}",
                x.shape()
            )));
        }
        x.softmax(-1)
    }

    fn inv(&self, y: &Tensor) -> FireResult<Tensor> {
        validate_float_tensor("SoftmaxTransform::inv", y)?;
        if y.rank() < 1 {
            return Err(FireError::ShapeMismatch(format!(
                "SoftmaxTransform::inv: expected rank >= 1, got shape {}",
                y.shape()
            )));
        }
        y.log()
    }

    fn log_abs_det_jacobian(&self, _x: &Tensor, _y: &Tensor) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "SoftmaxTransform is not bijective; log_abs_det_jacobian is undefined".into(),
        ))
    }

    #[inline]
    fn domain_event_dim(&self) -> usize {
        1
    }

    #[inline]
    fn codomain_event_dim(&self) -> usize {
        1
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

// ---------------------------------------------------------------------------
// 2. CorrCholeskyTransform
// ---------------------------------------------------------------------------

/// Bijective transform mapping unconstrained vectors `[..., D*(D-1)/2]` onto lower-triangular
/// Cholesky factors `[..., D, D]` of $D \times D$ correlation matrices (positive diagonals and
/// unit-norm rows), matching `torch.distributions.transforms.CorrCholeskyTransform`.
#[derive(Debug, Clone, Copy, Default)]
pub struct CorrCholeskyTransform;

impl CorrCholeskyTransform {
    /// Creates a [`CorrCholeskyTransform`].
    #[inline]
    pub const fn new() -> Self {
        Self
    }

    fn validate_square_matrix(y: &Tensor, op: &str) -> FireResult<usize> {
        validate_float_tensor(op, y)?;
        let rank = y.rank();
        if rank < 2 {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: expected rank >= 2, got shape {}",
                y.shape()
            )));
        }
        let rows = y.dims()[rank - 2];
        let cols = y.dims()[rank - 1];
        if rows != cols || rows == 0 {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: expected non-empty square matrix [..., D, D], got shape {}",
                y.shape()
            )));
        }
        Ok(rows)
    }
}

impl Transform for CorrCholeskyTransform {
    fn call(&self, x: &Tensor) -> FireResult<Tensor> {
        validate_float_tensor("CorrCholeskyTransform::call", x)?;
        let rank = x.rank();
        if rank < 1 {
            return Err(FireError::ShapeMismatch(format!(
                "CorrCholeskyTransform::call: expected rank >= 1, got shape {}",
                x.shape()
            )));
        }
        let n = x.dims()[rank - 1];
        let d = corr_cholesky_dim_from_len(n, "CorrCholeskyTransform::call")?;
        let batch = &x.dims()[..rank - 1];

        if d == 1 {
            let mut out_dims = Vec::with_capacity(batch.len() + 2);
            out_dims.extend_from_slice(batch);
            out_dims.extend_from_slice(&[1, 1]);
            return Tensor::ones(&out_dims, x.dtype(), x.device());
        }

        let eps = finfo(x.dtype())?.eps;
        let t = x.tanh()?.clamp(Some(-1.0 + eps), Some(1.0 - eps))?;
        let r_strict = vec_to_tril_matrix(&t, d, -1)?;
        let z = r_strict.square()?;
        let one = scalar_like(1.0, x)?;
        let z1m_cumprod_sqrt = one.sub(&z)?.sqrt()?.cumprod(-1)?;

        let mut ones_dims = Vec::with_capacity(batch.len() + 2);
        ones_dims.extend_from_slice(batch);
        ones_dims.extend_from_slice(&[d, 1]);
        let ones_col = Tensor::ones(&ones_dims, x.dtype(), x.device())?;
        let prefix = z1m_cumprod_sqrt.narrow(-1, 0, d - 1)?;
        let scale_cols = Tensor::cat(&[&ones_col, &prefix], -1)?;

        let eye = no_grad(|| Tensor::eye(d, None, x.dtype(), x.device()))?;
        let r = r_strict.add(&eye)?;
        r.mul(&scale_cols)
    }

    fn inv(&self, y: &Tensor) -> FireResult<Tensor> {
        let d = Self::validate_square_matrix(y, "CorrCholeskyTransform::inv")?;
        let rank = y.rank();
        let batch = &y.dims()[..rank - 2];

        if d == 1 {
            let mut out_dims = Vec::with_capacity(batch.len() + 1);
            out_dims.extend_from_slice(batch);
            out_dims.push(0);
            return Tensor::zeros(&out_dims, y.dtype(), y.device());
        }

        let one = scalar_like(1.0, y)?;
        let y_cumsum = one.sub(&y.square()?.cumsum(-1)?)?;
        let mut ones_dims = Vec::with_capacity(batch.len() + 2);
        ones_dims.extend_from_slice(batch);
        ones_dims.extend_from_slice(&[d, 1]);
        let ones_col = Tensor::ones(&ones_dims, y.dtype(), y.device())?;
        let tail = y_cumsum.narrow(-1, 0, d - 1)?;
        let y_cumsum_shifted = Tensor::cat(&[&ones_col, &tail], -1)?;

        // Gather strictly lower-triangular entries BEFORE taking sqrt so near-zero diagonal
        // remainders never trigger sqrt of tiny negative rounding residuals.
        let y_vec = tril_matrix_to_vec(y, -1)?;
        let y_cumsum_vec = tril_matrix_to_vec(&y_cumsum_shifted, -1)?;
        let t = y_vec.div(&y_cumsum_vec.sqrt()?)?;
        atanh_tensor(&t)
    }

    fn log_abs_det_jacobian(&self, x: &Tensor, y: &Tensor) -> FireResult<Tensor> {
        validate_same_float_pair("CorrCholeskyTransform::log_abs_det_jacobian", x, y)?;
        if x.rank() < 1 {
            return Err(FireError::ShapeMismatch(format!(
                "CorrCholeskyTransform::log_abs_det_jacobian: expected x rank >= 1, got {}",
                x.shape()
            )));
        }
        let d = Self::validate_square_matrix(y, "CorrCholeskyTransform::log_abs_det_jacobian")?;
        let expected_n = d * (d - 1) / 2;
        let actual_n = x.dims()[x.rank() - 1];
        if actual_n != expected_n {
            return Err(FireError::ShapeMismatch(format!(
                "CorrCholeskyTransform::log_abs_det_jacobian: expected x trailing len {expected_n} for D={d}, got {actual_n}"
            )));
        }

        if d == 1 {
            let y_batch = &y.dims()[..y.rank() - 2];
            let x_batch = &x.dims()[..x.rank() - 1];
            let out_batch = Shape::broadcast(&Shape::new(x_batch), &Shape::new(y_batch))?;
            return Tensor::zeros(out_batch.dims(), x.dtype(), x.device());
        }

        let stick_breaking_logdet = if d >= 3 {
            let one = scalar_like(1.0, y)?;
            let y1m_cumsum = one.sub(&y.square()?.cumsum(-1)?)?;
            let y1m_tril = tril_matrix_to_vec(&y1m_cumsum, -2)?;
            let half = scalar_like(0.5, y)?;
            half.mul(&y1m_tril.log()?.sum_dim(-1, false)?)?
        } else {
            let y_batch = &y.dims()[..y.rank() - 2];
            Tensor::zeros(y_batch, y.dtype(), y.device())?
        };

        let neg_two = scalar_like(-2.0, x)?;
        let ln2 = scalar_like(LN_2, x)?;
        let sp = softplus_tensor(&neg_two.mul(x)?)?;
        let tanh_logdet = neg_two.mul(&x.add(&sp)?.sub(&ln2)?.sum_dim(-1, false)?)?;
        stick_breaking_logdet.add(&tanh_logdet)
    }

    #[inline]
    fn domain_event_dim(&self) -> usize {
        1
    }

    #[inline]
    fn codomain_event_dim(&self) -> usize {
        2
    }
}

// ---------------------------------------------------------------------------
// 3. CatTransform
// ---------------------------------------------------------------------------

/// Transform functor that splits inputs along `dim` into chunks of `lengths`, applies each
/// corresponding transform independently, and concatenates the results along `dim`, matching
/// `torch.distributions.transforms.CatTransform`.
#[derive(Debug, Clone)]
pub struct CatTransform<T = AnyTransform> {
    /// Sub-transforms applied to each consecutive chunk along [`Self::dim`].
    pub transforms: Vec<T>,
    /// Axis along which inputs are split and outputs are concatenated.
    pub dim: isize,
    /// Chunk sizes along [`Self::dim`], matching `transforms.len()`.
    pub lengths: Vec<usize>,
}

impl<T: Transform> CatTransform<T> {
    /// Creates a [`CatTransform`] after validating non-empty `transforms` and matching `lengths`.
    pub fn new(transforms: Vec<T>, dim: isize, lengths: Vec<usize>) -> FireResult<Self> {
        if transforms.is_empty() {
            return Err(FireError::InvalidArgument(
                "CatTransform::new: `transforms` must be non-empty".into(),
            ));
        }
        if transforms.len() != lengths.len() {
            return Err(FireError::InvalidArgument(format!(
                "CatTransform::new: lengths ({}) must match transforms ({})",
                lengths.len(),
                transforms.len()
            )));
        }
        lengths.iter().try_fold(0usize, |acc, &len| {
            acc.checked_add(len).ok_or_else(|| {
                FireError::InvalidArgument(
                    "CatTransform::new: sum of `lengths` overflows usize".into(),
                )
            })
        })?;
        Ok(Self {
            transforms,
            dim,
            lengths,
        })
    }

    /// Creates a [`CatTransform`] with unit length `1` for every sub-transform (PyTorch default
    /// `lengths=None`).
    pub fn with_unit_lengths(transforms: Vec<T>, dim: isize) -> FireResult<Self> {
        let lengths = vec![1usize; transforms.len()];
        Self::new(transforms, dim, lengths)
    }

    /// Total expected extent along [`Self::dim`] (`sum(lengths)`).
    #[inline]
    pub fn total_length(&self) -> usize {
        self.lengths
            .iter()
            .copied()
            .fold(0usize, usize::saturating_add)
    }
}

impl<T: Transform> Transform for CatTransform<T> {
    fn call(&self, x: &Tensor) -> FireResult<Tensor> {
        validate_float_tensor("CatTransform::call", x)?;
        let axis = x.shape().resolve_dim(self.dim)?;
        let expected_len = self.total_length();
        if x.dims()[axis] != expected_len {
            return Err(FireError::ShapeMismatch(format!(
                "CatTransform::call: x.size({axis}) = {} must equal total length {expected_len}",
                x.dims()[axis]
            )));
        }
        let mut yslices = Vec::with_capacity(self.transforms.len());
        let mut start = 0usize;
        for (tr, &len) in self.transforms.iter().zip(&self.lengths) {
            let xslice = x.narrow(axis as isize, start, len)?;
            yslices.push(tr.call(&xslice)?);
            start += len;
        }
        let refs: Vec<&Tensor> = yslices.iter().collect();
        Tensor::cat(&refs, axis as isize)
    }

    fn inv(&self, y: &Tensor) -> FireResult<Tensor> {
        validate_float_tensor("CatTransform::inv", y)?;
        let axis = y.shape().resolve_dim(self.dim)?;
        let expected_len = self.total_length();
        if y.dims()[axis] != expected_len {
            return Err(FireError::ShapeMismatch(format!(
                "CatTransform::inv: y.size({axis}) = {} must equal total length {expected_len}",
                y.dims()[axis]
            )));
        }
        let mut xslices = Vec::with_capacity(self.transforms.len());
        let mut start = 0usize;
        for (tr, &len) in self.transforms.iter().zip(&self.lengths) {
            let yslice = y.narrow(axis as isize, start, len)?;
            xslices.push(tr.inv(&yslice)?);
            start += len;
        }
        let refs: Vec<&Tensor> = xslices.iter().collect();
        Tensor::cat(&refs, axis as isize)
    }

    fn log_abs_det_jacobian(&self, x: &Tensor, y: &Tensor) -> FireResult<Tensor> {
        validate_same_float_pair("CatTransform::log_abs_det_jacobian", x, y)?;
        let axis_x = x.shape().resolve_dim(self.dim)?;
        let axis_y = y.shape().resolve_dim(self.dim)?;
        let expected_len = self.total_length();
        if x.dims()[axis_x] != expected_len {
            return Err(FireError::ShapeMismatch(format!(
                "CatTransform::log_abs_det_jacobian: x.size({axis_x}) = {} must equal total length {expected_len}",
                x.dims()[axis_x]
            )));
        }
        if y.dims()[axis_y] != expected_len {
            return Err(FireError::ShapeMismatch(format!(
                "CatTransform::log_abs_det_jacobian: y.size({axis_y}) = {} must equal total length {expected_len}",
                y.dims()[axis_y]
            )));
        }

        let ev = self.domain_event_dim();
        let mut logdetjacs = Vec::with_capacity(self.transforms.len());
        let mut start = 0usize;
        for (tr, &len) in self.transforms.iter().zip(&self.lengths) {
            let xslice = x.narrow(axis_x as isize, start, len)?;
            let yslice = y.narrow(axis_y as isize, start, len)?;
            let mut ld = tr.log_abs_det_jacobian(&xslice, &yslice)?;
            let t_ev = tr.domain_event_dim();
            if t_ev < ev {
                ld = sum_rightmost(&ld, ev - t_ev)?;
            }
            logdetjacs.push(ld);
            start += len;
        }

        // Matches PyTorch CatTransform.log_abs_det_jacobian: concatenate if the split axis
        // remains a batch dim after accounting for `event_dim`, otherwise sum across chunks.
        let neg_dim = (axis_x as isize) - (x.rank() as isize);
        let ladj_dim = neg_dim + (ev as isize);
        if ladj_dim < 0 {
            let refs: Vec<&Tensor> = logdetjacs.iter().collect();
            Tensor::cat(&refs, ladj_dim)
        } else {
            let mut iter = logdetjacs.into_iter();
            let Some(mut acc) = iter.next() else {
                return Err(FireError::InvalidArgument(
                    "CatTransform::log_abs_det_jacobian: `transforms` must be non-empty".into(),
                ));
            };
            for term in iter {
                acc = acc.add(&term)?;
            }
            Ok(acc)
        }
    }

    fn domain_event_dim(&self) -> usize {
        self.transforms
            .iter()
            .map(Transform::domain_event_dim)
            .max()
            .unwrap_or(0)
    }

    fn codomain_event_dim(&self) -> usize {
        self.transforms
            .iter()
            .map(Transform::codomain_event_dim)
            .max()
            .unwrap_or(0)
    }

    fn bijective(&self) -> bool {
        self.transforms.iter().all(Transform::bijective)
    }
}

// ---------------------------------------------------------------------------
// 4. StackTransform
// ---------------------------------------------------------------------------

/// Transform functor that unbinds inputs along `dim`, applies each corresponding transform to its
/// slice, and stacks the results back along `dim`, matching
/// `torch.distributions.transforms.StackTransform`.
#[derive(Debug, Clone)]
pub struct StackTransform<T = AnyTransform> {
    /// Sub-transforms applied to each slice unbound along [`Self::dim`].
    pub transforms: Vec<T>,
    /// Axis along which inputs are unbound and outputs are stacked.
    pub dim: isize,
}

impl<T: Transform> StackTransform<T> {
    /// Creates a [`StackTransform`] after validating that `transforms` is non-empty.
    pub fn new(transforms: Vec<T>, dim: isize) -> FireResult<Self> {
        if transforms.is_empty() {
            return Err(FireError::InvalidArgument(
                "StackTransform::new: `transforms` must be non-empty".into(),
            ));
        }
        Ok(Self { transforms, dim })
    }
}

impl<T: Transform> Transform for StackTransform<T> {
    fn call(&self, x: &Tensor) -> FireResult<Tensor> {
        validate_float_tensor("StackTransform::call", x)?;
        let axis = x.shape().resolve_dim(self.dim)?;
        if x.dims()[axis] != self.transforms.len() {
            return Err(FireError::ShapeMismatch(format!(
                "StackTransform::call: x.size({axis}) = {} must equal len(transforms) = {}",
                x.dims()[axis],
                self.transforms.len()
            )));
        }
        let slices = x.unbind(axis as isize)?;
        let mut yslices = Vec::with_capacity(self.transforms.len());
        for (slice, tr) in slices.iter().zip(&self.transforms) {
            yslices.push(tr.call(slice)?);
        }
        let refs: Vec<&Tensor> = yslices.iter().collect();
        Tensor::stack(&refs, self.dim)
    }

    fn inv(&self, y: &Tensor) -> FireResult<Tensor> {
        validate_float_tensor("StackTransform::inv", y)?;
        let axis = y.shape().resolve_dim(self.dim)?;
        if y.dims()[axis] != self.transforms.len() {
            return Err(FireError::ShapeMismatch(format!(
                "StackTransform::inv: y.size({axis}) = {} must equal len(transforms) = {}",
                y.dims()[axis],
                self.transforms.len()
            )));
        }
        let slices = y.unbind(axis as isize)?;
        let mut xslices = Vec::with_capacity(self.transforms.len());
        for (slice, tr) in slices.iter().zip(&self.transforms) {
            xslices.push(tr.inv(slice)?);
        }
        let refs: Vec<&Tensor> = xslices.iter().collect();
        Tensor::stack(&refs, self.dim)
    }

    fn log_abs_det_jacobian(&self, x: &Tensor, y: &Tensor) -> FireResult<Tensor> {
        validate_same_float_pair("StackTransform::log_abs_det_jacobian", x, y)?;
        let axis_x = x.shape().resolve_dim(self.dim)?;
        let axis_y = y.shape().resolve_dim(self.dim)?;
        if x.dims()[axis_x] != self.transforms.len() {
            return Err(FireError::ShapeMismatch(format!(
                "StackTransform::log_abs_det_jacobian: x.size({axis_x}) = {} must equal len(transforms) = {}",
                x.dims()[axis_x],
                self.transforms.len()
            )));
        }
        if y.dims()[axis_y] != self.transforms.len() {
            return Err(FireError::ShapeMismatch(format!(
                "StackTransform::log_abs_det_jacobian: y.size({axis_y}) = {} must equal len(transforms) = {}",
                y.dims()[axis_y],
                self.transforms.len()
            )));
        }
        let xslices = x.unbind(axis_x as isize)?;
        let yslices = y.unbind(axis_y as isize)?;
        let mut logdetjacs = Vec::with_capacity(self.transforms.len());
        for ((xs, ys), tr) in xslices.iter().zip(&yslices).zip(&self.transforms) {
            logdetjacs.push(tr.log_abs_det_jacobian(xs, ys)?);
        }
        let refs: Vec<&Tensor> = logdetjacs.iter().collect();
        Tensor::stack(&refs, self.dim)
    }

    fn domain_event_dim(&self) -> usize {
        let mut ev = self
            .transforms
            .iter()
            .map(Transform::domain_event_dim)
            .max()
            .unwrap_or(0);
        if self.dim + (ev as isize) < 0 {
            ev += 1;
        }
        ev
    }

    fn codomain_event_dim(&self) -> usize {
        let mut ev = self
            .transforms
            .iter()
            .map(Transform::codomain_event_dim)
            .max()
            .unwrap_or(0);
        if self.dim + (ev as isize) < 0 {
            ev += 1;
        }
        ev
    }

    fn bijective(&self) -> bool {
        self.transforms.iter().all(Transform::bijective)
    }
}

// ---------------------------------------------------------------------------
// 5. CumulativeDistributionTransform
// ---------------------------------------------------------------------------

/// Base continuous univariate distribution supplying `cdf`, `icdf`, and `log_prob` for
/// [`CumulativeDistributionTransform`].
#[derive(Debug, Clone)]
pub enum BaseCdfDist {
    /// Gaussian distribution $\mathcal{N}(\mu, \sigma^2)$.
    Normal(Normal),
    /// Continuous uniform distribution $\mathcal{U}(a, b)$.
    Uniform(Uniform),
    /// Exponential distribution $\operatorname{Exp}(\lambda)$.
    Exponential(Exponential),
    /// Laplace distribution $\operatorname{Laplace}(\mu, b)$.
    Laplace(Laplace),
    /// Gumbel distribution $\operatorname{Gumbel}(\mu, \beta)$.
    Gumbel(Gumbel),
    /// Logistic distribution $\operatorname{Logistic}(\mu, s)$ with CDF $\sigma((x - \mu)/s)$.
    Logistic {
        /// Location parameter $\mu$.
        loc: Tensor,
        /// Strictly positive scale parameter $s > 0$.
        scale: Tensor,
    },
}

impl BaseCdfDist {
    /// Creates a [`BaseCdfDist::Normal`] after validating `scale > 0`.
    pub fn normal(loc: Tensor, scale: Tensor) -> FireResult<Self> {
        Ok(Self::Normal(Normal::new(loc, scale)?))
    }

    /// Creates a [`BaseCdfDist::Uniform`] after validating `low < high`.
    pub fn uniform(low: Tensor, high: Tensor) -> FireResult<Self> {
        Ok(Self::Uniform(Uniform::new(low, high)?))
    }

    /// Creates a [`BaseCdfDist::Exponential`] after validating `rate > 0`.
    pub fn exponential(rate: Tensor) -> FireResult<Self> {
        Ok(Self::Exponential(Exponential::new(rate)?))
    }

    /// Creates a [`BaseCdfDist::Laplace`] after validating `scale > 0`.
    pub fn laplace(loc: Tensor, scale: Tensor) -> FireResult<Self> {
        Ok(Self::Laplace(Laplace::new(loc, scale)?))
    }

    /// Creates a [`BaseCdfDist::Gumbel`] after validating `scale > 0`.
    pub fn gumbel(loc: Tensor, scale: Tensor) -> FireResult<Self> {
        Ok(Self::Gumbel(Gumbel::new(loc, scale)?))
    }

    /// Creates a [`BaseCdfDist::Logistic`] after broadcasting and validating `scale > 0`.
    pub fn logistic(loc: Tensor, scale: Tensor) -> FireResult<Self> {
        let (loc, scale) = broadcast_float_pair("BaseCdfDist::logistic", &loc, &scale)?;
        validate_no_nan("BaseCdfDist::logistic", "loc", &loc)?;
        validate_positive_finite("BaseCdfDist::logistic", "scale", &scale)?;
        Ok(Self::Logistic { loc, scale })
    }

    /// Evaluates the cumulative distribution function $F(x)$.
    pub fn cdf(&self, value: &Tensor) -> FireResult<Tensor> {
        match self {
            Self::Normal(d) => d.cdf(value),
            Self::Uniform(d) => d.cdf(value),
            Self::Exponential(d) => d.cdf(value),
            Self::Laplace(d) => d.cdf(value),
            Self::Gumbel(d) => d.cdf(value),
            Self::Logistic { loc, scale } => {
                validate_same_float_pair("BaseCdfDist::Logistic::cdf", loc, value)?;
                value.sub(loc)?.div(scale)?.sigmoid()
            }
        }
    }

    /// Evaluates the inverse cumulative distribution function (quantile) $F^{-1}(y)$.
    pub fn icdf(&self, value: &Tensor) -> FireResult<Tensor> {
        match self {
            Self::Normal(d) => d.icdf(value),
            Self::Uniform(d) => d.icdf(value),
            Self::Exponential(d) => d.icdf(value),
            Self::Laplace(d) => d.icdf(value),
            Self::Gumbel(d) => d.icdf(value),
            Self::Logistic { loc, scale } => {
                validate_same_float_pair("BaseCdfDist::Logistic::icdf", loc, value)?;
                loc.add(&scale.mul(&logit(value, None)?)?)
            }
        }
    }

    /// Evaluates the log probability density $\ln f(x) = \ln |dF(x)/dx|$.
    pub fn log_prob(&self, value: &Tensor) -> FireResult<Tensor> {
        match self {
            Self::Normal(d) => d.log_prob(value),
            Self::Uniform(d) => d.log_prob(value),
            Self::Exponential(d) => d.log_prob(value),
            Self::Laplace(d) => d.log_prob(value),
            Self::Gumbel(d) => d.log_prob(value),
            Self::Logistic { loc, scale } => {
                validate_same_float_pair("BaseCdfDist::Logistic::log_prob", loc, value)?;
                let z = value.sub(loc)?.div(scale)?;
                softplus_tensor(&z)?
                    .neg()?
                    .sub(&softplus_tensor(&z.neg()?)?)?
                    .sub(&scale.log()?)
            }
        }
    }
}

impl From<Normal> for BaseCdfDist {
    fn from(d: Normal) -> Self {
        Self::Normal(d)
    }
}

impl From<Uniform> for BaseCdfDist {
    fn from(d: Uniform) -> Self {
        Self::Uniform(d)
    }
}

impl From<Exponential> for BaseCdfDist {
    fn from(d: Exponential) -> Self {
        Self::Exponential(d)
    }
}

impl From<Laplace> for BaseCdfDist {
    fn from(d: Laplace) -> Self {
        Self::Laplace(d)
    }
}

impl From<Gumbel> for BaseCdfDist {
    fn from(d: Gumbel) -> Self {
        Self::Gumbel(d)
    }
}

/// Bijective probability integral transform $y = F(x)$, $x = F^{-1}(y)$,
/// $\ln |dy/dx| = \ln p(x)$ via the CDF of a continuous univariate distribution, matching
/// `torch.distributions.transforms.CumulativeDistributionTransform`.
#[derive(Debug, Clone)]
pub struct CumulativeDistributionTransform {
    /// Base distribution supplying `cdf`, `icdf`, and `log_prob`.
    pub distribution: BaseCdfDist,
}

impl CumulativeDistributionTransform {
    /// Creates a [`CumulativeDistributionTransform`] from any distribution convertible into
    /// [`BaseCdfDist`].
    #[inline]
    pub fn new(distribution: impl Into<BaseCdfDist>) -> Self {
        Self {
            distribution: distribution.into(),
        }
    }

    /// Convenience constructor for a Normal CDF transform.
    pub fn from_normal(loc: Tensor, scale: Tensor) -> FireResult<Self> {
        Ok(Self::new(BaseCdfDist::normal(loc, scale)?))
    }

    /// Convenience constructor for a Uniform CDF transform.
    pub fn from_uniform(low: Tensor, high: Tensor) -> FireResult<Self> {
        Ok(Self::new(BaseCdfDist::uniform(low, high)?))
    }

    /// Convenience constructor for an Exponential CDF transform.
    pub fn from_exponential(rate: Tensor) -> FireResult<Self> {
        Ok(Self::new(BaseCdfDist::exponential(rate)?))
    }

    /// Convenience constructor for a Logistic CDF transform.
    pub fn from_logistic(loc: Tensor, scale: Tensor) -> FireResult<Self> {
        Ok(Self::new(BaseCdfDist::logistic(loc, scale)?))
    }
}

impl Transform for CumulativeDistributionTransform {
    fn call(&self, x: &Tensor) -> FireResult<Tensor> {
        self.distribution.cdf(x)
    }

    fn inv(&self, y: &Tensor) -> FireResult<Tensor> {
        self.distribution.icdf(y)
    }

    fn log_abs_det_jacobian(&self, x: &Tensor, _y: &Tensor) -> FireResult<Tensor> {
        self.distribution.log_prob(x)
    }

    #[inline]
    fn domain_event_dim(&self) -> usize {
        0
    }

    #[inline]
    fn codomain_event_dim(&self) -> usize {
        0
    }

    #[inline]
    fn sign(&self) -> Option<f64> {
        Some(1.0)
    }

    #[inline]
    fn bijective(&self) -> bool {
        true
    }
}

// ---------------------------------------------------------------------------
// 6. IndependentTransform
// ---------------------------------------------------------------------------

/// Wrapper reinterpreting `reinterpreted_batch_ndims` extra rightmost batch dimensions of a
/// `base_transform` as event dimensions, summing `log_abs_det_jacobian` across them, matching
/// `torch.distributions.transforms.IndependentTransform`.
#[derive(Debug, Clone)]
pub struct IndependentTransform<T = AnyTransform> {
    /// Underlying transform whose forward and inverse mappings are delegated unchanged.
    pub base_transform: T,
    /// Number of additional trailing dimensions summed in [`Self::log_abs_det_jacobian`].
    pub reinterpreted_batch_ndims: usize,
}

impl<T: Transform> IndependentTransform<T> {
    /// Creates an [`IndependentTransform`] around `base_transform`.
    #[inline]
    pub fn new(base_transform: T, reinterpreted_batch_ndims: usize) -> Self {
        Self {
            base_transform,
            reinterpreted_batch_ndims,
        }
    }
}

impl<T: Transform> Transform for IndependentTransform<T> {
    fn call(&self, x: &Tensor) -> FireResult<Tensor> {
        if x.rank() < self.domain_event_dim() {
            return Err(FireError::ShapeMismatch(format!(
                "IndependentTransform::call: input rank {} is smaller than domain_event_dim {}",
                x.rank(),
                self.domain_event_dim()
            )));
        }
        self.base_transform.call(x)
    }

    fn inv(&self, y: &Tensor) -> FireResult<Tensor> {
        if y.rank() < self.codomain_event_dim() {
            return Err(FireError::ShapeMismatch(format!(
                "IndependentTransform::inv: input rank {} is smaller than codomain_event_dim {}",
                y.rank(),
                self.codomain_event_dim()
            )));
        }
        self.base_transform.inv(y)
    }

    fn log_abs_det_jacobian(&self, x: &Tensor, y: &Tensor) -> FireResult<Tensor> {
        if x.rank() < self.domain_event_dim() {
            return Err(FireError::ShapeMismatch(format!(
                "IndependentTransform::log_abs_det_jacobian: x rank {} < domain_event_dim {}",
                x.rank(),
                self.domain_event_dim()
            )));
        }
        if y.rank() < self.codomain_event_dim() {
            return Err(FireError::ShapeMismatch(format!(
                "IndependentTransform::log_abs_det_jacobian: y rank {} < codomain_event_dim {}",
                y.rank(),
                self.codomain_event_dim()
            )));
        }
        let raw = self.base_transform.log_abs_det_jacobian(x, y)?;
        sum_rightmost(&raw, self.reinterpreted_batch_ndims)
    }

    #[inline]
    fn domain_event_dim(&self) -> usize {
        self.base_transform
            .domain_event_dim()
            .saturating_add(self.reinterpreted_batch_ndims)
    }

    #[inline]
    fn codomain_event_dim(&self) -> usize {
        self.base_transform
            .codomain_event_dim()
            .saturating_add(self.reinterpreted_batch_ndims)
    }

    fn sign(&self) -> Option<f64> {
        self.base_transform.sign()
    }

    fn bijective(&self) -> bool {
        self.base_transform.bijective()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transforms::{AffineTransform, ExpTransform, SigmoidTransform};
    use fire_tensor::{gradcheck, GradcheckConfig};

    fn assert_close(label: &str, got: &[f64], expected: &[f64], tol: f64) {
        assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
        for (i, (&g, &e)) in got.iter().zip(expected).enumerate() {
            assert!(
                (g - e).abs() <= tol,
                "{label}[{i}]: got {g:.15}, expected {e:.15}, diff={} (tol={tol})",
                (g - e).abs()
            );
        }
    }

    #[test]
    fn softmax_transform_parity() -> FireResult<()> {
        let tr = SoftmaxTransform::new();
        assert!(!tr.bijective());
        assert_eq!(tr.domain_event_dim(), 1);
        assert_eq!(tr.codomain_event_dim(), 1);

        let x = Tensor::from_f64(&[0.4, -0.7, 1.1], &[3], Device::Cpu)?;
        let y = tr.call(&x)?;
        let x_rec = tr.inv(&y)?;
        assert_close(
            "softmax_y",
            &y.to_f64_vec()?,
            &[
                0.298_808_609_034_248_66,
                0.099_464_745_507_546_11,
                0.601_726_645_458_205_3,
            ],
            1e-12,
        );
        assert_close(
            "softmax_inv",
            &x_rec.to_f64_vec()?,
            &[
                -1.207_952_014_109_588_7,
                -2.307_952_014_109_589,
                -0.507_952_014_109_588_7,
            ],
            1e-12,
        );
        assert!(tr.log_abs_det_jacobian(&x, &y).is_err());
        Ok(())
    }

    #[test]
    fn corr_cholesky_transform_parity_and_gradcheck() -> FireResult<()> {
        let tr = CorrCholeskyTransform::new();
        assert!(tr.bijective());
        assert_eq!(tr.domain_event_dim(), 1);
        assert_eq!(tr.codomain_event_dim(), 2);

        let x = Tensor::from_f64(&[0.42, -0.28, 0.62], &[3], Device::Cpu)?.with_requires_grad(true);
        let y = tr.call(&x)?;
        assert_eq!(y.dims(), &[3, 3]);
        assert_close(
            "corr_chol_y",
            &y.to_f64_vec()?,
            &[
                1.0,
                0.0,
                0.0,
                0.396_930_432_005_077_55,
                0.917_848_697_851_809_7,
                0.0,
                -0.272_905_080_563_132_73,
                0.530_207_740_030_906_9,
                0.802_746_890_005_902_3,
            ],
            1e-12,
        );
        let x_rec = tr.inv(&y)?;
        assert_close(
            "corr_chol_inv",
            &x_rec.to_f64_vec()?,
            &[0.42, -0.28, 0.62],
            1e-12,
        );

        let ladj = tr.log_abs_det_jacobian(&x, &y)?;
        assert_eq!(ladj.dims(), &[] as &[usize]);
        assert_close(
            "corr_chol_ladj",
            &ladj.to_f64_vec()?,
            &[-0.649_575_325_375_444],
            1e-12,
        );

        // D=2 edge case (no diag=-2 entries)
        let x2 = Tensor::from_f64(&[0.5], &[1], Device::Cpu)?;
        let y2 = tr.call(&x2)?;
        assert_eq!(y2.dims(), &[2, 2]);
        assert_close(
            "corr_chol_d2_inv",
            &tr.inv(&y2)?.to_f64_vec()?,
            &[0.5],
            1e-12,
        );
        let expected_d2_ladj = (1.0 - 0.5_f64.tanh().powi(2)).ln();
        assert_close(
            "corr_chol_d2_ladj",
            &tr.log_abs_det_jacobian(&x2, &y2)?.to_f64_vec()?,
            &[expected_d2_ladj],
            1e-12,
        );

        let cfg = GradcheckConfig::default();
        gradcheck(|ins| tr.call(&ins[0]), &[&x], cfg)?;

        // Invalid length (2 is not D*(D-1)/2)
        let bad = Tensor::from_f64(&[0.1, 0.2], &[2], Device::Cpu)?;
        assert!(tr.call(&bad).is_err());
        Ok(())
    }

    #[test]
    fn cat_stack_cdf_independent_transforms_parity() -> FireResult<()> {
        // CatTransform
        let affine = AffineTransform::new(
            Tensor::from_f64(&[1.0], &[], Device::Cpu)?,
            Tensor::from_f64(&[2.0], &[], Device::Cpu)?,
            0,
        )?;
        let cat = CatTransform::<AnyTransform>::new(
            vec![ExpTransform.into(), affine.into()],
            -1,
            vec![2, 2],
        )?;
        let x_cat = Tensor::from_f64(&[0.2, 0.5, -0.4, 0.7], &[4], Device::Cpu)?;
        let y_cat = cat.call(&x_cat)?;
        let rec_cat = cat.inv(&y_cat)?;
        let ladj_cat = cat.log_abs_det_jacobian(&x_cat, &y_cat)?;
        assert_close(
            "cat_y",
            &y_cat.to_f64_vec()?,
            &[1.221_402_758_160_169_9, 1.648_721_270_700_128_2, 0.2, 2.4],
            1e-12,
        );
        assert_close(
            "cat_rec",
            &rec_cat.to_f64_vec()?,
            &[0.2, 0.5, -0.4, 0.7],
            1e-12,
        );
        assert_close(
            "cat_ladj",
            &ladj_cat.to_f64_vec()?,
            &[0.2, 0.5, LN_2, LN_2],
            1e-12,
        );

        // StackTransform
        let stack = StackTransform::<AnyTransform>::new(
            vec![ExpTransform.into(), SigmoidTransform.into()],
            -1,
        )?;
        let x_st = Tensor::from_f64(&[0.2, -0.4, 0.6, 0.1], &[2, 2], Device::Cpu)?;
        let y_st = stack.call(&x_st)?;
        let rec_st = stack.inv(&y_st)?;
        let ladj_st = stack.log_abs_det_jacobian(&x_st, &y_st)?;
        assert_close(
            "stack_y",
            &y_st.to_f64_vec()?,
            &[
                1.221_402_758_160_169_9,
                0.401_312_339_887_548,
                1.822_118_800_390_508_9,
                0.524_979_187_478_94,
            ],
            1e-12,
        );
        assert_close(
            "stack_rec",
            &rec_st.to_f64_vec()?,
            &[0.2, -0.4, 0.6, 0.1],
            1e-12,
        );
        assert_close(
            "stack_ladj",
            &ladj_st.to_f64_vec()?,
            &[0.2, -1.426_030_504_799_905_3, 0.6, -1.388_793_320_147_141_9],
            1e-12,
        );

        // CumulativeDistributionTransform (Normal + Logistic roundtrip)
        let cdf_n = CumulativeDistributionTransform::from_normal(
            Tensor::from_f64(&[0.2], &[], Device::Cpu)?,
            Tensor::from_f64(&[1.3], &[], Device::Cpu)?,
        )?;
        let x_n = Tensor::from_f64(&[-0.9, 0.2, 1.4], &[3], Device::Cpu)?;
        let y_n = cdf_n.call(&x_n)?;
        let rec_n = cdf_n.inv(&y_n)?;
        let ladj_n = cdf_n.log_abs_det_jacobian(&x_n, &y_n)?;
        assert_close(
            "cdf_y",
            &y_n.to_f64_vec()?,
            &[0.198_733_457_852_170_78, 0.5, 0.822_016_443_836_389_6],
            1e-6,
        );
        assert_close("cdf_rec", &rec_n.to_f64_vec()?, &[-0.9, 0.2, 1.4], 1e-12);
        assert_close(
            "cdf_ladj",
            &ladj_n.to_f64_vec()?,
            &[
                -1.539_290_963_352_637,
                -1.181_302_797_672_163_7,
                -1.607_338_300_630_743_6,
            ],
            1e-12,
        );

        let cdf_log = CumulativeDistributionTransform::from_logistic(
            Tensor::from_f64(&[0.5], &[], Device::Cpu)?,
            Tensor::from_f64(&[2.0], &[], Device::Cpu)?,
        )?;
        let y_l = cdf_log.call(&x_n)?;
        assert_close(
            "cdf_logistic_rec",
            &cdf_log.inv(&y_l)?.to_f64_vec()?,
            &[-0.9, 0.2, 1.4],
            1e-12,
        );

        // IndependentTransform (including Box<dyn Transform>)
        let ind = IndependentTransform::new(Box::new(ExpTransform) as Box<dyn Transform>, 1);
        let x_ind = Tensor::from_f64(&[0.1, -0.3, 0.4, 0.5, -0.1, -0.6], &[2, 3], Device::Cpu)?;
        let y_ind = ind.call(&x_ind)?;
        let rec_ind = ind.inv(&y_ind)?;
        let ladj_ind = ind.log_abs_det_jacobian(&x_ind, &y_ind)?;
        assert_eq!(ladj_ind.dims(), &[2]);
        assert_close(
            "ind_rec",
            &rec_ind.to_f64_vec()?,
            &x_ind.to_f64_vec()?,
            1e-12,
        );
        assert_close("ind_ladj", &ladj_ind.to_f64_vec()?, &[0.2, -0.2], 1e-12);

        // CatTransform over CorrCholeskyTransform (domain_event_dim=1, codomain_event_dim=2)
        let cat_corr = CatTransform::new(
            vec![CorrCholeskyTransform::new(), CorrCholeskyTransform::new()],
            0,
            vec![2, 2],
        )?;
        let x_corr = Tensor::from_f64(
            &[
                0.42, -0.28, 0.62, -0.15, 0.35, 0.21, 0.50, -0.40, 0.12, -0.31, 0.18, -0.25,
            ],
            &[4, 3],
            Device::Cpu,
        )?;
        let y_corr = cat_corr.call(&x_corr)?;
        assert_eq!(y_corr.dims(), &[4, 3, 3]);
        let ladj_corr = cat_corr.log_abs_det_jacobian(&x_corr, &y_corr)?;
        assert_eq!(ladj_corr.dims(), &[4]);
        let ref_ladj = CorrCholeskyTransform::new().log_abs_det_jacobian(&x_corr, &y_corr)?;
        assert_close(
            "cat_corr_ladj",
            &ladj_corr.to_f64_vec()?,
            &ref_ladj.to_f64_vec()?,
            1e-12,
        );

        // Overflowing CatTransform lengths rejected; IndependentTransform event dims saturate
        assert!(matches!(
            CatTransform::new(vec![ExpTransform, ExpTransform], 0, vec![usize::MAX, 1],),
            Err(FireError::InvalidArgument(_))
        ));
        let ind_sat = IndependentTransform::new(CorrCholeskyTransform::new(), usize::MAX);
        assert_eq!(ind_sat.domain_event_dim(), usize::MAX);
        assert_eq!(ind_sat.codomain_event_dim(), usize::MAX);
        Ok(())
    }
}
