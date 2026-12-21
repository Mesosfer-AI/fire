use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::autograd::{is_grad_enabled, no_grad, reduce_grad_to_shape};
use crate::ops::complex_fft::{complex, imag, view_as_complex, view_as_real};
use crate::ops::scalar_const_f64_like;
use crate::tensor::Tensor;

/// Conjugate transpose (`X^H = conj(X^T)`) over the last two matrix axes.
#[inline]
pub(crate) fn adjoint(x: &Tensor) -> FireResult<Tensor> {
    x.conj()?.transpose(-2, -1)
}

/// Reduces a broadcasted complex (or real) gradient tensor back to `target_shape`
/// without CPU fallback on iGPU and preserving autograd.
pub(crate) fn reduce_complex_grad_to_shape(
    grad: &Tensor,
    target_shape: &Shape,
) -> FireResult<Tensor> {
    if grad.shape() == target_shape {
        return Ok(grad.clone());
    }
    if !grad.dtype().is_complex() {
        return reduce_grad_to_shape(grad, target_shape);
    }
    let target_dims = target_shape.dims();
    if grad.rank() < target_dims.len() {
        return Err(FireError::ShapeMismatch(format!(
            "Cannot reduce complex gradient shape {} to higher-rank target {}",
            grad.shape(),
            target_shape
        )));
    }
    let mut cur = view_as_real(grad)?;
    let target_real_rank = target_dims.len() + 1;
    while cur.rank() > target_real_rank {
        cur = cur.sum_dim(0, false)?;
    }
    for (dim, &target_size) in target_dims.iter().enumerate() {
        let cur_size = cur.dims()[dim];
        if target_size == 1 && cur_size != 1 {
            cur = cur.sum_dim(dim as isize, true)?;
        } else if target_size != cur_size {
            return Err(FireError::ShapeMismatch(format!(
                "Cannot reduce complex gradient shape {} to target {}",
                grad.shape(),
                target_shape
            )));
        }
    }
    view_as_complex(&cur)
}

#[inline]
pub(super) fn validate_complex_dtype(op: &str, t: &Tensor) -> FireResult<()> {
    if t.dtype().is_complex() {
        Ok(())
    } else {
        Err(FireError::DTypeMismatch(format!(
            "{op}: requires Complex64 or Complex128 dtype, got {}",
            t.dtype()
        )))
    }
}

pub(super) fn require_matrix_shape<'a>(
    shape: &'a Shape,
    op: &str,
) -> FireResult<(&'a [usize], usize, usize)> {
    let dims = shape.dims();
    if dims.len() < 2 {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: expected a tensor with at least 2 dimensions, got shape {shape}"
        )));
    }
    let r = dims.len();
    Ok((&dims[..r - 2], dims[r - 2], dims[r - 1]))
}

pub(super) fn require_square_shape<'a>(
    shape: &'a Shape,
    op: &str,
) -> FireResult<(&'a [usize], usize)> {
    let (batch, m, n) = require_matrix_shape(shape, op)?;
    if m != n {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: expected square matrices (M == N), got shape {shape}"
        )));
    }
    Ok((batch, m))
}

pub(super) fn shape_with_tail(batch: &[usize], tail: &[usize]) -> FireResult<Shape> {
    let mut dims = Vec::with_capacity(batch.len() + tail.len());
    dims.extend_from_slice(batch);
    dims.extend_from_slice(tail);
    Shape::try_new(&dims)
}

pub(super) fn check_non_inference_outputs(op: &str, outputs: &[&Tensor]) -> FireResult<()> {
    for (i, t) in outputs.iter().enumerate() {
        if t.is_inference() {
            return Err(FireError::InvalidArgument(format!(
                "{op}: cannot attach autograd graph to inference output {i}"
            )));
        }
    }
    Ok(())
}

/// Real scalar constant matching the component precision (`F32` for `Complex64`, `F64` for `Complex128`).
#[inline]
pub(super) fn real_scalar_const_like(val: f64, like: &Tensor) -> FireResult<Tensor> {
    let shape: &[usize] = if like.rank() == 0 { &[] } else { &[1] };
    Tensor::full_with_dtype(shape, val, like.dtype().real_dtype(), like.device())
}

/// Builds an `[n, n]` `DType::Bool` diagonal mask (`true` iff `i == j`) on `device`.
fn diag_bool_mask(n: usize, device: Device) -> FireResult<Tensor> {
    if n == 0 {
        return Tensor::zeros(&[0, 0], DType::Bool, device);
    }
    let idx = Tensor::arange_i64(0, n as i64, 1, DType::I32, device)?;
    idx.unsqueeze(1)?.eq_tensor(&idx.unsqueeze(0)?)
}

/// Embeds a batched real or complex vector `v [..., n]` into a diagonal matrix `[..., n, n]`,
/// preserving autograd (including `Complex64`/`Complex128`).
pub(super) fn diag_embed_any(v: &Tensor) -> FireResult<Tensor> {
    let rank = v.rank();
    if rank == 0 {
        return Err(FireError::ShapeMismatch(
            "diag_embed_any requires rank >= 1".into(),
        ));
    }
    let n = v.dims()[rank - 1];
    if n == 0 {
        let mut out_dims = v.dims().to_vec();
        out_dims.push(0);
        return Tensor::zeros(&out_dims, v.dtype(), v.device());
    }
    let real_dt = v.dtype().real_dtype();
    let eye = no_grad(|| -> FireResult<Tensor> {
        let mask = diag_bool_mask(n, v.device())?;
        let one = Tensor::ones(&[1, 1], real_dt, v.device())?;
        let zero = Tensor::zeros(&[1, 1], real_dt, v.device())?;
        Tensor::where_cond(&mask, &one, &zero)
    })?;
    v.unsqueeze(-1)?.mul(&eye)
}

/// Zeroes the main diagonal of `[..., n, n]` (real or complex), differentiable for both.
pub(super) fn zero_diag_any(mat: &Tensor) -> FireResult<Tensor> {
    let n = mat.dims()[mat.rank() - 1];
    if n == 0 {
        return Ok(mat.clone());
    }
    let real_dt = mat.dtype().real_dtype();
    let off_mask = no_grad(|| -> FireResult<Tensor> {
        let mask = diag_bool_mask(n, mat.device())?;
        let zero = Tensor::zeros(&[1, 1], real_dt, mat.device())?;
        let one = Tensor::ones(&[1, 1], real_dt, mat.device())?;
        Tensor::where_cond(&mask, &zero, &one)
    })?;
    mat.mul(&off_mask)
}

/// Replaces the main diagonal of `[..., n, n]` (real or complex) with `1.0`, differentiable for both.
pub(super) fn set_diag_to_one_any(mat: &Tensor) -> FireResult<Tensor> {
    let n = mat.dims()[mat.rank() - 1];
    if n == 0 {
        return Ok(mat.clone());
    }
    let real_dt = mat.dtype().real_dtype();
    let (off_mask, eye) = no_grad(|| -> FireResult<(Tensor, Tensor)> {
        let mask = diag_bool_mask(n, mat.device())?;
        let zero = Tensor::zeros(&[1, 1], real_dt, mat.device())?;
        let one = Tensor::ones(&[1, 1], real_dt, mat.device())?;
        let off = Tensor::where_cond(&mask, &zero, &one)?;
        let diag = Tensor::where_cond(&mask, &one, &zero)?;
        Ok((off, diag))
    })?;
    mat.mul(&off_mask)?.add(&eye)
}

/// Differentiable lower-triangular mask for complex or real tensors.
pub(super) fn complex_tril(x: &Tensor, diagonal: isize) -> FireResult<Tensor> {
    if !x.dtype().is_complex() || !is_grad_enabled() {
        return x.tril(diagonal);
    }
    let dims = x.dims();
    let r = dims.len();
    let rows = dims[r - 2];
    let cols = dims[r - 1];
    let mask = no_grad(|| {
        Tensor::ones(&[rows, cols], x.dtype().real_dtype(), x.device())?.tril(diagonal)
    })?;
    x.mul(&mask)
}

/// Differentiable upper-triangular mask for complex or real tensors.
pub(super) fn complex_triu(x: &Tensor, diagonal: isize) -> FireResult<Tensor> {
    if !x.dtype().is_complex() || !is_grad_enabled() {
        return x.triu(diagonal);
    }
    let dims = x.dims();
    let r = dims.len();
    let rows = dims[r - 2];
    let cols = dims[r - 1];
    let mask = no_grad(|| {
        Tensor::ones(&[rows, cols], x.dtype().real_dtype(), x.device())?.triu(diagonal)
    })?;
    x.mul(&mask)
}

/// Converts a real tensor `x` (`F32`/`F64`) to its complex counterpart (`Complex64`/`Complex128`)
/// with zero imaginary part.
pub(super) fn real_to_complex(x: &Tensor) -> FireResult<Tensor> {
    if x.dtype().is_complex() {
        return Ok(x.clone());
    }
    let zeros = Tensor::zeros(x.dims(), x.dtype(), x.device())?;
    complex(x, &zeros)
}

/// Verifies that a loss depending on complex eigenvectors `V` is invariant to per-column phase
/// transformations `v_j -> e^{i theta_j} v_j` (matching PyTorch `FunctionsManual.cpp:4090-4103`).
pub(super) fn check_eigenvector_phase_invariance(
    op: &str,
    vh_gv: &Tensor,
    gv: &Tensor,
) -> FireResult<()> {
    let violated = no_grad(|| -> FireResult<bool> {
        let im_diag = imag(&vh_gv.diagonal(0, -2, -1)?)?.abs()?;
        let col_norm = gv.abs()?.square()?.sum_dim(-2, false)?.sqrt()?;
        let atol = scalar_const_f64_like(1e-2, &im_diag)?;
        let rtol = scalar_const_f64_like(1e-2, &im_diag)?;
        let tol = atol.add(&rtol.mul(&col_norm)?)?;
        im_diag.gt_tensor(&tol)?.any()
    })?;
    if violated {
        return Err(FireError::InvalidArgument(format!(
            "{op}: The eigenvectors in V are not unique for complex outputs; \
             the loss function must be invariant to complex phase transformations of eigenvectors"
        )));
    }
    Ok(())
}
