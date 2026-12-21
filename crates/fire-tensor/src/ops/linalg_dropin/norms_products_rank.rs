use std::sync::Arc;

use fire_types::{finfo, DType, Device, FireError, FireResult, Shape};

use super::helpers::{
    check_non_inference_outputs, checked_product, require_matrix_shape, require_square_shape,
    validate_linalg_dtype, ZeroGradUnaryBackward,
};
use crate::autograd::{is_grad_enabled, no_grad, SavedSlot};
use crate::ops::comp_search_grid::vander;
use crate::ops::complex_fft::{complex, imag, real, view_as_complex, view_as_real};
use crate::ops::linalg_full::{eigvalsh, matrix_norm, svdvals, MatrixNormOrd};
use crate::ops::{validate_same_device, validate_same_dtype};
use crate::tensor::Tensor;

/// Computes the numerical rank of matrices `[..., M, N]` as a `DType::I64` tensor of counts,
/// matching `torch.linalg.matrix_rank`.
pub fn linalg_matrix_rank(
    a: &Tensor,
    atol: Option<f64>,
    rtol: Option<f64>,
    hermitian: bool,
) -> FireResult<Tensor> {
    validate_linalg_dtype("linalg_matrix_rank", a)?;
    let (batch, m, n) = if hermitian {
        let (b, sq) = require_square_shape(a.shape(), "linalg_matrix_rank")?;
        (b, sq, sq)
    } else {
        require_matrix_shape(a.shape(), "linalg_matrix_rank")?
    };

    if a.device() == Device::Meta {
        return Tensor::zeros(batch, DType::I64, Device::Meta);
    }
    let k = m.min(n);
    if k == 0 || a.numel() == 0 {
        return Tensor::zeros(batch, DType::I64, a.device());
    }

    let real_dt = a.dtype().real_dtype();
    let eff_atol = atol.unwrap_or(0.0);
    let eff_rtol = match rtol {
        Some(r) => r,
        None => {
            if atol.is_some() {
                0.0
            } else {
                (m.max(n) as f64) * finfo(real_dt)?.eps
            }
        }
    };

    let counts = no_grad(|| -> FireResult<Vec<i64>> {
        let s = if hermitian {
            eigvalsh(a, 'L')?.abs()?
        } else {
            svdvals(a)?
        };
        let s_vals = s.to_f64_vec()?;
        let batch_count = checked_product(batch, "linalg_matrix_rank")?;
        let mut ranks = Vec::with_capacity(batch_count);
        for b in 0..batch_count {
            let slice = &s_vals[b * k..(b + 1) * k];
            let mut s_max = 0.0f64;
            let mut has_nan = false;
            for &v in slice {
                if v.is_nan() {
                    has_nan = true;
                    break;
                }
                if v > s_max {
                    s_max = v;
                }
            }
            if has_nan {
                ranks.push(0);
                continue;
            }
            let tol = eff_atol.max(eff_rtol * s_max);
            let count = slice.iter().filter(|&&v| v > tol).count() as i64;
            ranks.push(count);
        }
        Ok(ranks)
    })?;

    Tensor::from_i64(&counts, batch, a.device())
}

fn eval_multi_dot_chain(
    mats: &[Tensor],
    split: &[Vec<usize>],
    i: usize,
    j: usize,
) -> FireResult<Tensor> {
    if i == j {
        return Ok(mats[i].clone());
    }
    let m = split[i][j];
    let left = eval_multi_dot_chain(mats, split, i, m)?;
    let right = eval_multi_dot_chain(mats, split, m + 1, j)?;
    left.matmul(&right)
}

/// Efficiently multiplies two or more 2-D matrices (with optional 1-D first and/or last vectors)
/// using optimal Matrix Chain Multiplication dynamic programming (`O(k^3)`), matching
/// `torch.linalg.multi_dot`.
pub fn linalg_multi_dot(tensors: &[&Tensor]) -> FireResult<Tensor> {
    let k = tensors.len();
    if k < 2 {
        return Err(FireError::InvalidArgument(format!(
            "linalg_multi_dot: expects at least 2 tensors, got {k}"
        )));
    }
    let first = tensors[0];
    let first_1d = first.rank() == 1;
    let last_1d = tensors[k - 1].rank() == 1;

    let mut mats = Vec::with_capacity(k);
    for (idx, &t) in tensors.iter().enumerate() {
        validate_same_device("linalg_multi_dot", first, t)?;
        validate_same_dtype("linalg_multi_dot", first, t)?;
        if !(t.dtype().is_floating_point() || t.dtype().is_complex()) {
            return Err(FireError::DTypeMismatch(format!(
                "linalg_multi_dot: unsupported dtype {}",
                t.dtype()
            )));
        }
        if idx == 0 && t.rank() == 1 {
            mats.push(t.unsqueeze(0)?);
        } else if idx + 1 == k && t.rank() == 1 {
            mats.push(t.unsqueeze(1)?);
        } else if t.rank() == 2 {
            mats.push(t.clone());
        } else {
            return Err(FireError::ShapeMismatch(format!(
                "linalg_multi_dot: tensor {idx} has unsupported rank {} (shape {})",
                t.rank(),
                t.shape()
            )));
        }
    }

    let mut p = Vec::with_capacity(k + 1);
    p.push(mats[0].dims()[0]);
    for (idx, m) in mats.iter().enumerate() {
        if m.dims()[0] != p[idx] {
            return Err(FireError::ShapeMismatch(format!(
                "linalg_multi_dot: dimension mismatch between tensor {} ({:?}) and tensor {} ({:?})",
                idx.saturating_sub(1),
                mats[idx.saturating_sub(1)].dims(),
                idx,
                m.dims()
            )));
        }
        p.push(m.dims()[1]);
    }

    let mut cost = vec![vec![0u128; k]; k];
    let mut split = vec![vec![0usize; k]; k];
    for chain_len in 2..=k {
        for i in 0..=(k - chain_len) {
            let j = i + chain_len - 1;
            let mut best_cost = u128::MAX;
            let mut best_m = i;
            for m in i..j {
                let mul_cost = (p[i] as u128)
                    .saturating_mul(p[m + 1] as u128)
                    .saturating_mul(p[j + 1] as u128);
                let cand = cost[i][m]
                    .saturating_add(cost[m + 1][j])
                    .saturating_add(mul_cost);
                if cand < best_cost {
                    best_cost = cand;
                    best_m = m;
                }
            }
            cost[i][j] = best_cost;
            split[i][j] = best_m;
        }
    }

    let mut out = eval_multi_dot_chain(&mats, &split, 0, k - 1)?;
    if first_1d && last_1d {
        out = out.squeeze_dim(0)?.squeeze_dim(0)?;
    } else if first_1d {
        out = out.squeeze_dim(0)?;
    } else if last_1d {
        out = out.squeeze_dim(-1)?;
    }
    Ok(out)
}

/// Computes the batched vector dot product of `x` and `y` along `dim` (conjugating `x` for complex
/// dtypes), matching `torch.linalg.vecdot`.
pub fn linalg_vecdot(x: &Tensor, y: &Tensor, dim: isize) -> FireResult<Tensor> {
    validate_same_device("linalg_vecdot", x, y)?;
    if !(x.dtype().is_floating_point() || x.dtype().is_complex()) {
        return Err(FireError::DTypeMismatch(format!(
            "linalg_vecdot: unsupported dtype {}",
            x.dtype()
        )));
    }
    if !(y.dtype().is_floating_point() || y.dtype().is_complex()) {
        return Err(FireError::DTypeMismatch(format!(
            "linalg_vecdot: unsupported dtype {}",
            y.dtype()
        )));
    }
    let out_shape = Shape::broadcast(x.shape(), y.shape())?;
    if out_shape.rank() == 0 {
        return Err(FireError::ShapeMismatch(
            "linalg_vecdot: inputs must have at least 1 dimension".into(),
        ));
    }
    let d = out_shape.resolve_dim(dim)?;

    let target_dt = DType::promote(x.dtype(), y.dtype());
    let promote = |t: &Tensor| -> FireResult<Tensor> {
        if t.dtype() == target_dt {
            return Ok(t.clone());
        }
        if target_dt.is_complex() {
            let real_dt = target_dt.real_dtype();
            if t.dtype().is_complex() {
                let re = real(t)?.to_dtype(real_dt)?;
                let im = imag(t)?.to_dtype(real_dt)?;
                complex(&re, &im)
            } else {
                let re = if t.dtype() == real_dt {
                    t.clone()
                } else {
                    t.to_dtype(real_dt)?
                };
                let im = Tensor::zeros(re.dims(), real_dt, re.device())?;
                complex(&re, &im)
            }
        } else {
            t.to_dtype(target_dt)
        }
    };

    let xp = promote(x)?;
    let yp = promote(y)?;
    let x_conj = if target_dt.is_complex() {
        xp.conj()?
    } else {
        xp
    };
    let prod = x_conj.mul(&yp)?;
    if target_dt.is_complex() {
        let as_real = view_as_real(&prod)?;
        let summed = as_real.sum_dim(d as isize, false)?;
        view_as_complex(&summed)
    } else {
        prod.sum_dim(d as isize, false)
    }
}

fn parse_vector_norm_ord(ord: Option<&str>) -> FireResult<f64> {
    let Some(raw) = ord else {
        return Ok(2.0);
    };
    let s = raw.trim().to_ascii_lowercase();
    match s.as_str() {
        "inf" | "+inf" | "infinity" | "+infinity" => Ok(f64::INFINITY),
        "-inf" | "-infinity" => Ok(f64::NEG_INFINITY),
        "fro" | "nuc" => Err(FireError::InvalidArgument(format!(
            "linalg_norm: matrix norm order '{raw}' is not valid for vector norms"
        ))),
        _ => {
            let p = s.parse::<f64>().map_err(|_| {
                FireError::InvalidArgument(format!(
                    "linalg_norm: invalid vector norm order '{raw}'"
                ))
            })?;
            if p.is_nan() {
                return Err(FireError::InvalidArgument(
                    "linalg_norm: ord cannot be NaN".into(),
                ));
            }
            Ok(p)
        }
    }
}

fn parse_matrix_norm_ord(ord: Option<&str>) -> FireResult<MatrixNormOrd> {
    let Some(raw) = ord else {
        return Ok(MatrixNormOrd::Fro);
    };
    let s = raw.trim().to_ascii_lowercase();
    match s.as_str() {
        "fro" => Ok(MatrixNormOrd::Fro),
        "nuc" => Ok(MatrixNormOrd::Nuc),
        "inf" | "+inf" | "infinity" | "+infinity" => Ok(MatrixNormOrd::Inf),
        "-inf" | "-infinity" => Ok(MatrixNormOrd::NegInf),
        _ => match s.parse::<f64>() {
            Ok(2.0) => Ok(MatrixNormOrd::Two),
            Ok(-2.0) => Ok(MatrixNormOrd::NegTwo),
            Ok(1.0) => Ok(MatrixNormOrd::One),
            Ok(-1.0) => Ok(MatrixNormOrd::NegOne),
            Ok(v) if v == f64::INFINITY => Ok(MatrixNormOrd::Inf),
            Ok(v) if v == f64::NEG_INFINITY => Ok(MatrixNormOrd::NegInf),
            _ => Err(FireError::InvalidArgument(format!(
                "linalg_norm: unsupported matrix norm order '{raw}'"
            ))),
        },
    }
}

pub(super) fn vector_norm_real_or_complex(
    a: &Tensor,
    p: f64,
    dims: &[isize],
    keepdim: bool,
) -> FireResult<Tensor> {
    if a.rank() == 0 {
        if dims.len() > 1 {
            return Err(FireError::InvalidArgument(format!(
                "linalg_norm: duplicate or excess dimensions {dims:?} for 0-D scalar"
            )));
        }
        for &d in dims {
            let _ = a.shape().resolve_dim_or_scalar(d)?;
        }
        if p == 0.0 {
            let raw = no_grad(|| {
                let mag = if a.dtype().is_complex() {
                    a.complex_abs()?
                } else {
                    a.clone()
                };
                let nz = mag.ne_scalar(0.0)?;
                let one = Tensor::ones(&[], mag.dtype(), mag.device())?;
                let zero = Tensor::zeros(&[], mag.dtype(), mag.device())?;
                Tensor::where_cond(&nz, &one, &zero)
            })?;
            if is_grad_enabled() && a.requires_grad() {
                check_non_inference_outputs("linalg_norm", &[&raw])?;
                let node = ZeroGradUnaryBackward {
                    input: SavedSlot::new(a.clone()),
                };
                return Ok(raw.attach_grad_fn(Arc::new(node)));
            }
            return Ok(raw);
        }
        return if a.dtype().is_complex() {
            a.complex_abs()
        } else {
            a.abs()
        };
    }
    if a.dtype().is_complex() {
        let mag = a.complex_abs()?;
        mag.vector_norm(p, dims, keepdim)
    } else {
        a.vector_norm(p, dims, keepdim)
    }
}

/// Computes a vector or matrix norm following PyTorch's exact `torch.linalg.norm` dispatch rules.
pub fn linalg_norm(
    a: &Tensor,
    ord: Option<&str>,
    dims: Option<&[isize]>,
    keepdim: bool,
) -> FireResult<Tensor> {
    if !(a.dtype().is_floating_point() || a.dtype().is_complex()) {
        return Err(FireError::DTypeMismatch(format!(
            "linalg_norm: expected floating-point or complex dtype, got {}",
            a.dtype()
        )));
    }

    match dims {
        Some([d]) => {
            let p = parse_vector_norm_ord(ord)?;
            vector_norm_real_or_complex(a, p, &[*d], keepdim)
        }
        Some([d0, d1]) => {
            let mat_ord = parse_matrix_norm_ord(ord)?;
            matrix_norm(a, mat_ord, (*d0, *d1), keepdim)
        }
        Some([]) => {
            if let Some(o) = ord {
                if a.rank() == 2 {
                    let mat_ord = parse_matrix_norm_ord(Some(o))?;
                    return matrix_norm(a, mat_ord, (0, 1), keepdim);
                }
                if a.rank() <= 1 {
                    let p = parse_vector_norm_ord(Some(o))?;
                    return vector_norm_real_or_complex(a, p, &[], keepdim);
                }
                return Err(FireError::InvalidArgument(format!(
                    "linalg_norm: ord='{o}' with empty dims requires a 1-D or 2-D tensor, got rank {}",
                    a.rank()
                )));
            }
            vector_norm_real_or_complex(a, 2.0, &[], keepdim)
        }
        Some(ds) => Err(FireError::InvalidArgument(format!(
            "linalg_norm: dims must be a 1- or 2-element slice, got {} dims",
            ds.len()
        ))),
        None => match a.rank() {
            0 => {
                let p = parse_vector_norm_ord(ord)?;
                vector_norm_real_or_complex(a, p, &[], keepdim)
            }
            1 => {
                let p = parse_vector_norm_ord(ord)?;
                vector_norm_real_or_complex(a, p, &[0], keepdim)
            }
            2 => {
                let mat_ord = parse_matrix_norm_ord(ord)?;
                matrix_norm(a, mat_ord, (0, 1), keepdim)
            }
            rank => {
                if let Some(o) = ord {
                    return Err(FireError::InvalidArgument(format!(
                        "linalg_norm: when dims is None and ord ('{o}') is specified, \
                         input must be 1-D or 2-D, got {rank}-D shape {}",
                        a.shape()
                    )));
                }
                vector_norm_real_or_complex(a, 2.0, &[], keepdim)
            }
        },
    }
}

/// Alias for [`Tensor::diagonal`] matching `torch.linalg.diagonal` (PyTorch defaults:
/// `offset = 0`, `dim1 = -2`, `dim2 = -1`).
pub fn linalg_diagonal(a: &Tensor, offset: isize, dim1: isize, dim2: isize) -> FireResult<Tensor> {
    a.diagonal(offset, dim1, dim2)
}

/// Generates an increasing Vandermonde matrix `[..., M, N]` (`[1, x, x^2, ..., x^{N-1}]`) from a
/// 1-D or batched `[..., M]` tensor `x`, matching `torch.linalg.vander`.
pub fn linalg_vander(x: &Tensor, n: Option<usize>) -> FireResult<Tensor> {
    if x.rank() == 0 {
        return Err(FireError::ShapeMismatch(
            "linalg_vander: expects a tensor with at least 1 dimension, got 0-D scalar".into(),
        ));
    }

    let dims = x.dims();
    let m = dims[dims.len() - 1];
    let cols = n.unwrap_or(m);
    let dt = x.dtype();
    let dev = x.device();

    if dt.is_floating_point() || dt.is_complex() {
        let mut out_dims = dims.to_vec();
        out_dims.push(cols);
        if cols == 0 || cols == 1 {
            let raw = if cols == 0 {
                Tensor::zeros(&out_dims, dt, dev)?
            } else {
                Tensor::ones(&out_dims, dt, dev)?
            };
            if is_grad_enabled() && x.requires_grad() {
                check_non_inference_outputs("linalg_vander", &[&raw])?;
                let node = ZeroGradUnaryBackward {
                    input: SavedSlot::new(x.clone()),
                };
                return Ok(raw.attach_grad_fn(Arc::new(node)));
            }
            return Ok(raw);
        }
        let mut powers: Vec<Tensor> = Vec::with_capacity(cols);
        powers.push(Tensor::ones(dims, dt, dev)?);
        powers.push(x.clone());
        for k in 2..cols {
            let half = k / 2;
            let p = powers[half].mul(&powers[k - half])?;
            powers.push(p);
        }
        let refs: Vec<&Tensor> = powers.iter().collect();
        return Tensor::stack(&refs, -1);
    }

    if x.rank() == 1 {
        return vander(x, n, true);
    }
    let flat_len = x.numel();
    let flat = x.reshape(&[flat_len])?;
    let v_flat = vander(&flat, Some(cols), true)?;
    let mut out_dims = dims.to_vec();
    out_dims.push(cols);
    v_flat.reshape(&out_dims)
}
