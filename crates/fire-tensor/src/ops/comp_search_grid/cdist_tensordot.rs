use std::sync::Arc;

use fire_types::{FireError, FireResult, Shape};

use crate::autograd::{is_grad_enabled, reduce_grad_to_shape, GradNode, SavedSlot, SavedTensor};
use crate::ops::{
    scalar_const_f64_like, validate_float_dtype, validate_same_device, validate_same_dtype,
};
use crate::tensor::Tensor;

/// Contraction specification for [`tensordot`], matching `torch.tensordot(a, b, dims=...)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TensordotDims {
    /// Contract the last `n` dimensions of `a` with the first `n` dimensions of `b`
    /// (`Count(0)` computes the generalized outer product).
    Count(usize),
    /// Explicitly contract `dims_a[k]` of `a` with `dims_b[k]` of `b` (supports negative dims).
    Axes(Vec<isize>, Vec<isize>),
}

struct CdistBackward {
    state: SavedSlot<(Tensor, Tensor, SavedTensor, SavedTensor, SavedTensor)>,
    p: f64,
}

impl GradNode for CdistBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(x1, x2, _, _, _)| vec![x1.clone(), x2.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (x1_orig, x2_orig, saved_x1, saved_x2, saved_dist) = self.state.get()?;
        let x1 = saved_x1.check_and_get()?;
        let x2 = saved_x2.check_and_get()?;
        let dist = saved_dist.check_and_get()?;

        if is_grad_enabled() {
            let m_cols = x1.dims()[x1.rank() - 1];
            if dist.numel() == 0 || m_cols == 0 || self.p == 0.0 {
                let gx1 = if x1_orig.requires_grad() {
                    Some(Tensor::zeros_like(&x1_orig)?)
                } else {
                    None
                };
                let gx2 = if x2_orig.requires_grad() {
                    Some(Tensor::zeros_like(&x2_orig)?)
                } else {
                    None
                };
                return Ok(vec![gx1, gx2]);
            }

            let diff = x1.unsqueeze(-2)?.sub(&x2.unsqueeze(-3)?)?;
            let g_exp = grad_output.unsqueeze(-1)?;
            let zero = scalar_const_f64_like(0.0, &diff)?;
            let one = scalar_const_f64_like(1.0, &diff)?;

            let contrib = if self.p == 1.0 {
                g_exp.mul(&diff.sign()?)?
            } else if self.p == 2.0 {
                let d_exp = cdist(x1, x2, 2.0)?.unsqueeze(-1)?;
                let is_zero = d_exp.eq_scalar(0.0)?;
                let d_safe = Tensor::where_cond(&is_zero, &one, &d_exp)?;
                let diff_safe = Tensor::where_cond(&is_zero, &zero, &diff)?;
                Tensor::where_cond(&is_zero, &zero, &g_exp.mul(&diff_safe)?.div(&d_safe)?)?
            } else if self.p.is_infinite() {
                let d_exp = dist.unsqueeze(-1)?;
                let is_max = diff
                    .abs()?
                    .eq_tensor(&d_exp)?
                    .logical_and(&diff.ne_scalar(0.0)?)?;
                let is_nan = diff.isnan()?.logical_or(&d_exp.isnan()?)?;
                let nan_t = scalar_const_f64_like(f64::NAN, &diff)?;
                let base = Tensor::where_cond(&is_max, &g_exp.mul(&diff.sign()?)?, &zero)?;
                Tensor::where_cond(&is_nan, &nan_t, &base)?
            } else {
                let d_exp = cdist(x1, x2, self.p)?.unsqueeze(-1)?;
                let zero_mask = d_exp.eq_scalar(0.0)?.logical_or(&diff.eq_scalar(0.0)?)?;
                let d_safe = Tensor::where_cond(&zero_mask, &one, &d_exp)?;
                let diff_safe = Tensor::where_cond(&zero_mask, &one, &diff)?;
                let ratio = diff_safe.abs()?.div(&d_safe)?;
                let exp_t = scalar_const_f64_like(self.p - 1.0, &diff)?;
                let pow_ratio = ratio.log()?.mul(&exp_t)?.exp()?;
                let raw = g_exp.mul(&diff_safe.sign()?)?.mul(&pow_ratio)?;
                Tensor::where_cond(&zero_mask, &zero, &raw)?
            };

            let gx1 = if x1_orig.requires_grad() {
                let summed = contrib.sum_dim(-2, false)?;
                Some(reduce_grad_to_shape(&summed, x1_orig.shape())?)
            } else {
                None
            };
            let gx2 = if x2_orig.requires_grad() {
                let summed = contrib.sum_dim(-3, false)?.neg()?;
                Some(reduce_grad_to_shape(&summed, x2_orig.shape())?)
            } else {
                None
            };
            return Ok(vec![gx1, gx2]);
        }

        let (gx1_buf, gx2_buf) =
            Tensor::with_views(&[grad_output, x1, x2, dist], |views| match views {
                [vg, vx1, vx2, vd] => {
                    fire_backend::run_cdist_backward(*vg, *vx1, *vx2, *vd, self.p)
                }
                _ => Err(FireError::BackendError(
                    "cdist_backward: expected 4 tensor views".into(),
                )),
            })?;

        let gx1 = if x1_orig.requires_grad() {
            let raw = Tensor::from_storage_buffer(gx1_buf, x1.shape().clone(), x1.dtype());
            Some(reduce_grad_to_shape(&raw, x1_orig.shape())?)
        } else {
            None
        };
        let gx2 = if x2_orig.requires_grad() {
            let raw = Tensor::from_storage_buffer(gx2_buf, x2.shape().clone(), x2.dtype());
            Some(reduce_grad_to_shape(&raw, x2_orig.shape())?)
        } else {
            None
        };
        Ok(vec![gx1, gx2])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

/// Computes batched pairwise p-norm distances between row vectors of `x1` (`[..., P, M]`) and
/// `x2` (`[..., R, M]`), producing `[..., P, R]`, matching `torch.cdist`.
///
/// Supports `p = 0.0`, `p = 1.0`, `p = 2.0`, `p = f64::INFINITY`, and general finite `p > 0.0`
/// with full batch broadcasting and analytical reverse-mode autograd across CPU, OpenCL iGPU
/// (`cpu_fallback_ops == 0` for `F32`/`F16`/`BF16`), and Meta.
pub fn cdist(x1: &Tensor, x2: &Tensor, p: f64) -> FireResult<Tensor> {
    validate_same_device("cdist", x1, x2)?;
    validate_same_dtype("cdist", x1, x2)?;
    validate_float_dtype("cdist", x1)?;

    let (out_shape, out_buf) =
        Tensor::with_two_views(x1, x2, |v1, v2| fire_backend::run_cdist(v1, v2, p))?;
    let raw_out = Tensor::from_storage_buffer(out_buf, out_shape, x1.dtype());

    if !is_grad_enabled() || (!x1.requires_grad() && !x2.requires_grad()) {
        return Ok(raw_out);
    }

    let node = CdistBackward {
        state: SavedSlot::new((
            x1.clone(),
            x2.clone(),
            SavedTensor::save(x1)?,
            SavedTensor::save(x2)?,
            SavedTensor::save(&raw_out)?,
        )),
        p,
    };
    Ok(raw_out.attach_grad_fn(Arc::new(node)))
}

fn checked_dim_product(dims: &[usize], axes: &[usize], op: &str) -> FireResult<usize> {
    let mut prod = 1usize;
    for &ax in axes {
        prod = prod
            .checked_mul(dims[ax])
            .ok_or_else(|| FireError::InvalidArgument(format!("{op}: contracted size overflow")))?;
    }
    Ok(prod)
}

fn is_identity_perm(perm: &[usize]) -> bool {
    perm.iter().enumerate().all(|(i, &p)| i == p)
}

/// Computes generalized differentiable tensor contraction matching `torch.tensordot`.
///
/// Composes zero-copy `permute`, `reshape`, and native `matmul` (or broadcasted `mul` for
/// `dims = Count(0)` outer products), preserving full first- and higher-order autograd with
/// zero OpenCL iGPU host fallback.
pub fn tensordot(a: &Tensor, b: &Tensor, dims: TensordotDims) -> FireResult<Tensor> {
    validate_same_device("tensordot", a, b)?;
    validate_float_dtype("tensordot", a)?;
    validate_float_dtype("tensordot", b)?;
    if !crate::ops::amp::is_autocast_enabled() {
        validate_same_dtype("tensordot", a, b)?;
    }

    let ra = a.rank();
    let rb = b.rank();
    let (axes_a, axes_b): (Vec<usize>, Vec<usize>) = match dims {
        TensordotDims::Count(n) => {
            if n > ra || n > rb {
                return Err(FireError::ShapeMismatch(format!(
                    "tensordot(): cannot contract {n} dimensions for tensors of rank {ra} and {rb}"
                )));
            }
            ((ra - n..ra).collect(), (0..n).collect())
        }
        TensordotDims::Axes(raw_a, raw_b) => {
            if raw_a.len() != raw_b.len() {
                return Err(FireError::InvalidArgument(format!(
                    "tensordot(): dims_a length ({}) must match dims_b length ({})",
                    raw_a.len(),
                    raw_b.len()
                )));
            }
            let mut seen_a = vec![false; ra];
            let mut resolved_a = Vec::with_capacity(raw_a.len());
            for d in raw_a {
                let u = a.shape().resolve_dim(d)?;
                if seen_a[u] {
                    return Err(FireError::InvalidArgument(format!(
                        "tensordot(): duplicate dimension {d} (resolved {u}) in dims_a"
                    )));
                }
                seen_a[u] = true;
                resolved_a.push(u);
            }
            let mut seen_b = vec![false; rb];
            let mut resolved_b = Vec::with_capacity(raw_b.len());
            for d in raw_b {
                let u = b.shape().resolve_dim(d)?;
                if seen_b[u] {
                    return Err(FireError::InvalidArgument(format!(
                        "tensordot(): duplicate dimension {d} (resolved {u}) in dims_b"
                    )));
                }
                seen_b[u] = true;
                resolved_b.push(u);
            }
            (resolved_a, resolved_b)
        }
    };

    let a_dims = a.dims();
    let b_dims = b.dims();
    for (idx, (&da, &db)) in axes_a.iter().zip(&axes_b).enumerate() {
        if a_dims[da] != b_dims[db] {
            return Err(FireError::ShapeMismatch(format!(
                "tensordot(): contracted dim pair {idx} (a dim {da} size {} vs b dim {db} size {}) does not match",
                a_dims[da], b_dims[db]
            )));
        }
    }

    let mut is_contracted_a = vec![false; ra];
    for &da in &axes_a {
        is_contracted_a[da] = true;
    }
    let free_a: Vec<usize> = (0..ra).filter(|&d| !is_contracted_a[d]).collect();

    let mut is_contracted_b = vec![false; rb];
    for &db in &axes_b {
        is_contracted_b[db] = true;
    }
    let free_b: Vec<usize> = (0..rb).filter(|&d| !is_contracted_b[d]).collect();

    let mut out_dims = Vec::with_capacity(free_a.len() + free_b.len());
    for &d in &free_a {
        out_dims.push(a_dims[d]);
    }
    for &d in &free_b {
        out_dims.push(b_dims[d]);
    }
    let _ = Shape::try_new(&out_dims)?;

    let m = checked_dim_product(a_dims, &free_a, "tensordot")?;
    let k = checked_dim_product(a_dims, &axes_a, "tensordot")?;
    let n = checked_dim_product(b_dims, &free_b, "tensordot")?;

    // Outer product (`dims = 0`): reshape to `[m, 1]` * `[1, n]` -> `out_dims`.
    if axes_a.is_empty() {
        let a_col = a.reshape(&[m, 1])?;
        let b_row = b.reshape(&[1, n])?;
        let prod = a_col.mul(&b_row)?;
        return if prod.dims() == out_dims.as_slice() {
            Ok(prod)
        } else {
            prod.reshape(&out_dims)
        };
    }

    let mut perm_a = Vec::with_capacity(ra);
    perm_a.extend_from_slice(&free_a);
    perm_a.extend_from_slice(&axes_a);
    let a_perm = if is_identity_perm(&perm_a) {
        a.clone()
    } else {
        a.permute(&perm_a)?
    };

    let mut perm_b = Vec::with_capacity(rb);
    perm_b.extend_from_slice(&axes_b);
    perm_b.extend_from_slice(&free_b);
    let b_perm = if is_identity_perm(&perm_b) {
        b.clone()
    } else {
        b.permute(&perm_b)?
    };

    if free_a.is_empty() && free_b.is_empty() {
        let a_vec = a_perm.reshape(&[k])?;
        let b_vec = b_perm.reshape(&[k])?;
        return a_vec.matmul(&b_vec);
    }

    let a_mat = a_perm.reshape(&[m, k])?;
    let b_mat = b_perm.reshape(&[k, n])?;
    let prod = a_mat.matmul(&b_mat)?;
    if prod.dims() == out_dims.as_slice() {
        Ok(prod)
    } else {
        prod.reshape(&out_dims)
    }
}

impl Tensor {
    /// Batched pairwise p-norm distance matching `torch.cdist`.
    pub fn cdist(&self, other: &Tensor, p: f64) -> FireResult<Self> {
        cdist(self, other, p)
    }

    /// Generalized differentiable tensor contraction matching `torch.tensordot`.
    pub fn tensordot(&self, other: &Tensor, dims: TensordotDims) -> FireResult<Self> {
        tensordot(self, other, dims)
    }
}
