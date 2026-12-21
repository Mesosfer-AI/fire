use fire_types::{FireError, FireResult};

use super::helpers::{checked_product, validate_linalg_dtype};
use crate::ops::linalg_full::{inv, solve};
use crate::ops::{validate_same_device, validate_same_dtype};
use crate::tensor::Tensor;

/// Solves the tensor equation `tensordot(A, X, dims=X.ndim) = B` with optional axis permutation
/// `dims` moved to the trailing axes of `A` before solving, matching `torch.linalg.tensorsolve`.
pub fn linalg_tensorsolve(a: &Tensor, b: &Tensor, dims: Option<&[isize]>) -> FireResult<Tensor> {
    validate_same_device("linalg_tensorsolve", a, b)?;
    validate_same_dtype("linalg_tensorsolve", a, b)?;
    validate_linalg_dtype("linalg_tensorsolve", a)?;

    let a_moved = match dims {
        Some(ds) if !ds.is_empty() => {
            let rank = a.rank();
            if ds.len() > rank {
                return Err(FireError::InvalidArgument(format!(
                    "linalg_tensorsolve: dims length ({}) exceeds A rank ({rank})",
                    ds.len()
                )));
            }
            let start = rank - ds.len();
            let dest: Vec<isize> = (start..rank).map(|i| i as isize).collect();
            a.movedim(ds, &dest)?
        }
        _ => a.clone(),
    };

    if a_moved.rank() < b.rank() {
        return Err(FireError::ShapeMismatch(format!(
            "linalg_tensorsolve: A rank ({}) must be >= B rank ({})",
            a_moved.rank(),
            b.rank()
        )));
    }
    let b_rank = b.rank();
    if &a_moved.dims()[..b_rank] != b.dims() {
        return Err(FireError::ShapeMismatch(format!(
            "linalg_tensorsolve: leading dimensions of A ({:?}) must match B shape {}",
            &a_moved.dims()[..b_rank],
            b.shape()
        )));
    }

    let x_dims = a_moved.dims()[b_rank..].to_vec();
    let n_b = checked_product(b.dims(), "linalg_tensorsolve")?;
    let n_x = checked_product(&x_dims, "linalg_tensorsolve")?;
    if n_b != n_x {
        return Err(FireError::ShapeMismatch(format!(
            "linalg_tensorsolve: reshaped system [{n_b}, {n_x}] must be square"
        )));
    }

    let a_mat = a_moved.reshape(&[n_b, n_x])?;
    let b_vec = b.reshape(&[n_b])?;
    let x_vec = solve(&a_mat, &b_vec)?;
    x_vec.reshape(&x_dims)
}

/// Computes the multiplicative inverse of tensor `a` with respect to `tensordot(..., dims=ind)`,
/// matching `torch.linalg.tensorinv`.
pub fn linalg_tensorinv(a: &Tensor, ind: usize) -> FireResult<Tensor> {
    validate_linalg_dtype("linalg_tensorinv", a)?;
    if ind == 0 || ind > a.rank() {
        return Err(FireError::InvalidArgument(format!(
            "linalg_tensorinv: ind ({ind}) must satisfy 0 < ind <= rank ({})",
            a.rank()
        )));
    }
    let left_dims = &a.dims()[..ind];
    let right_dims = &a.dims()[ind..];
    let m = checked_product(left_dims, "linalg_tensorinv")?;
    let n = checked_product(right_dims, "linalg_tensorinv")?;
    if m != n {
        return Err(FireError::ShapeMismatch(format!(
            "linalg_tensorinv: prod(shape[..{ind}]) ({m}) must equal prod(shape[{ind}..]) ({n})"
        )));
    }

    let a_mat = a.reshape(&[m, n])?;
    let inv_mat = inv(&a_mat)?;
    let mut out_dims = Vec::with_capacity(a.rank());
    out_dims.extend_from_slice(right_dims);
    out_dims.extend_from_slice(left_dims);
    inv_mat.reshape(&out_dims)
}
