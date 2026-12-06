//! Differentiable `cdist`, `tensordot`, `searchsorted`, `bucketize`, `histc`, `histogram`,
//! `isin`, `meshgrid`, `cartesian_prod`, `block_diag`, and `vander` (Group 20).

use std::sync::Arc;

use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::autograd::{
    is_grad_enabled, no_grad, reduce_grad_to_shape, GradNode, SavedSlot, SavedTensor,
};
use crate::ops::compare::decode_bytes_to_i64;
use crate::ops::{
    scalar_const_f64_like, validate_float_dtype, validate_same_device, validate_same_dtype,
};
use crate::tensor::factories::encode_scalar_i64;
use crate::tensor::{checked_byte_len, Tensor};

// ============================================================================
// Public Configuration Enums
// ============================================================================

/// Contraction specification for [`tensordot`], matching `torch.tensordot(a, b, dims=...)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TensordotDims {
    /// Contract the last `n` dimensions of `a` with the first `n` dimensions of `b`
    /// (`Count(0)` computes the generalized outer product).
    Count(usize),
    /// Explicitly contract `dims_a[k]` of `a` with `dims_b[k]` of `b` (supports negative dims).
    Axes(Vec<isize>, Vec<isize>),
}

/// Bin specification for [`histogram`], matching `torch.histogram(input, bins=...)`.
#[derive(Debug, Clone, Copy)]
pub enum HistogramBins<'a> {
    /// Number of equal-width bins spanning `range` (or `[min(input), max(input)]`).
    Count(usize),
    /// Explicit monotonically non-decreasing 1-D tensor of `B + 1` bin edges.
    Edges(&'a Tensor),
}

/// Coordinate indexing convention for [`meshgrid`], matching `torch.meshgrid(..., indexing=...)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MeshgridIndexing {
    /// Matrix indexing (`"ij"`): output grid `k` varies along dimension `k`.
    Ij,
    /// Cartesian indexing (`"xy"`): swaps the first two dimensions when `tensors.len() >= 2`.
    Xy,
}

// ============================================================================
// Autograd Backward Nodes
// ============================================================================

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

struct BlockDiagBackward {
    inputs: SavedSlot<Vec<Tensor>>,
    orig_shapes: Vec<Shape>,
    spans: Vec<(usize, usize, usize, usize)>,
}

impl GradNode for BlockDiagBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.inputs.with_ref(Clone::clone).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let inputs = self.inputs.get()?;
        let mut grads = Vec::with_capacity(inputs.len());
        for ((inp, orig_shape), &(r_off, r_len, c_off, c_len)) in
            inputs.iter().zip(&self.orig_shapes).zip(&self.spans)
        {
            if inp.requires_grad() {
                let slice = grad_output
                    .narrow(0, r_off, r_len)?
                    .narrow(1, c_off, c_len)?;
                let g = if orig_shape.rank() == 2 {
                    slice
                } else {
                    slice.reshape(orig_shape.dims())?
                };
                grads.push(Some(g));
            } else {
                grads.push(None);
            }
        }
        Ok(grads)
    }

    fn release_variables(&self) {
        self.inputs.release();
    }
}

// ============================================================================
// 1. Pairwise Distance (`cdist`)
// ============================================================================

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

// ============================================================================
// 2. Generalized Tensor Contraction (`tensordot`)
// ============================================================================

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

// ============================================================================
// 3. Binary Search (`searchsorted`, `bucketize`)
// ============================================================================

/// Finds insertion indices in `sorted_sequence` that preserve sorted order for each element in
/// `values` (`right = false` lower bound, `right = true` upper bound), matching
/// `torch.searchsorted`.
///
/// Returns `DType::I32` when `out_int32` is `true`, otherwise `DType::I64`, with the exact shape
/// of `values`. Executes natively on CPU, OpenCL iGPU (`cpu_fallback_ops == 0`), and Meta.
pub fn searchsorted(
    sorted_sequence: &Tensor,
    values: &Tensor,
    out_int32: bool,
    right: bool,
) -> FireResult<Tensor> {
    let out_buf = Tensor::with_two_views(sorted_sequence, values, |vb, vv| {
        fire_backend::run_searchsorted(vb, vv, right, out_int32)
    })?;
    let out_dtype = if out_int32 { DType::I32 } else { DType::I64 };
    Ok(Tensor::from_storage_buffer(
        out_buf,
        values.shape().clone(),
        out_dtype,
    ))
}

/// Returns the bucket indices for each value in `input` according to 1-D sorted `boundaries`,
/// matching `torch.bucketize`.
///
/// Rejects non-1-D `boundaries` with `FireError::ShapeMismatch`. Executes natively on CPU,
/// OpenCL iGPU (`cpu_fallback_ops == 0`), and Meta.
pub fn bucketize(
    input: &Tensor,
    boundaries: &Tensor,
    out_int32: bool,
    right: bool,
) -> FireResult<Tensor> {
    if boundaries.rank() != 1 {
        return Err(FireError::ShapeMismatch(format!(
            "bucketize(): boundaries tensor must be 1D, got shape {}",
            boundaries.shape()
        )));
    }
    searchsorted(boundaries, input, out_int32, right)
}

// ============================================================================
// 4. Histograms (`histc`, `histogram`)
// ============================================================================

/// Computes the 1-D uniform histogram of `input` into `bins` equal-width bins over `[min, max]`
/// (auto-ranging from finite inputs when `min == 0.0 && max == 0.0`), matching `torch.histc`.
///
/// Executes natively across CPU, OpenCL iGPU (`cpu_fallback_ops == 0`), and Meta.
pub fn histc(input: &Tensor, bins: usize, min: f64, max: f64) -> FireResult<Tensor> {
    let out_buf = input.with_view(|vx| fire_backend::run_histc(vx, bins, min, max))?;
    Ok(Tensor::from_storage_buffer(
        out_buf,
        Shape::new(&[bins]),
        input.dtype(),
    ))
}

/// Computes a general 1-D histogram `(hist, bin_edges)` supporting uniform bin counts (with
/// optional `range`) or explicit monotonic `bin_edges`, optional element `weight`, and
/// probability `density` normalization, matching `torch.histogram`.
///
/// Executes natively across CPU, OpenCL iGPU (`cpu_fallback_ops == 0` for `F32`/`F16`/`BF16`),
/// and Meta.
pub fn histogram(
    input: &Tensor,
    bins: HistogramBins<'_>,
    range: Option<(f64, f64)>,
    weight: Option<&Tensor>,
    density: bool,
) -> FireResult<(Tensor, Tensor)> {
    let mut lock_tensors: Vec<&Tensor> = Vec::with_capacity(3);
    lock_tensors.push(input);
    let edges_idx = match bins {
        HistogramBins::Edges(e) => {
            let idx = lock_tensors.len();
            lock_tensors.push(e);
            Some(idx)
        }
        HistogramBins::Count(_) => None,
    };
    let weight_idx = match weight {
        Some(w) => {
            let idx = lock_tensors.len();
            lock_tensors.push(w);
            Some(idx)
        }
        None => None,
    };
    let num_bins = match bins {
        HistogramBins::Count(n) => n,
        HistogramBins::Edges(_) => 0,
    };

    let (hist_buf, edges_buf) = Tensor::with_views(&lock_tensors, |views| {
        let vin = *views
            .first()
            .ok_or_else(|| FireError::BackendError("histogram: missing input view".into()))?;
        let vedges = match edges_idx {
            Some(i) => Some(*views.get(i).ok_or_else(|| {
                FireError::BackendError("histogram: missing bin_edges view".into())
            })?),
            None => None,
        };
        let vweight =
            match weight_idx {
                Some(i) => Some(*views.get(i).ok_or_else(|| {
                    FireError::BackendError("histogram: missing weight view".into())
                })?),
                None => None,
            };
        fire_backend::run_histogram(vin, vedges, num_bins, range, vweight, density)
    })?;

    let b_count = match bins {
        HistogramBins::Count(n) => n,
        HistogramBins::Edges(e) => e.numel().saturating_sub(1),
    };
    let dtype = input.dtype();
    Ok((
        Tensor::from_storage_buffer(hist_buf, Shape::new(&[b_count]), dtype),
        Tensor::from_storage_buffer(edges_buf, Shape::new(&[b_count + 1]), dtype),
    ))
}

// ============================================================================
// 5. Set Membership (`isin`)
// ============================================================================

/// Tests whether each element of `elements` is present in `test_elements` (or absent when
/// `invert = true`), returning a `DType::Bool` tensor of `elements.shape()`, matching `torch.isin`.
///
/// Executes natively across CPU, OpenCL iGPU (`cpu_fallback_ops == 0`), and Meta.
pub fn isin(
    elements: &Tensor,
    test_elements: &Tensor,
    _assume_unique: bool,
    invert: bool,
) -> FireResult<Tensor> {
    let out_buf = Tensor::with_two_views(elements, test_elements, |ve, vt| {
        fire_backend::run_isin(ve, vt, invert)
    })?;
    Ok(Tensor::from_storage_buffer(
        out_buf,
        elements.shape().clone(),
        DType::Bool,
    ))
}

// ============================================================================
// 6. Grid & Matrix Builders (`meshgrid`, `cartesian_prod`, `block_diag`, `vander`)
// ============================================================================

/// Constructs coordinate grids from 0-D or 1-D input tensors using zero-copy `unsqueeze` +
/// `expand` views, matching `torch.meshgrid(*tensors, indexing=...)`.
///
/// Preserves full autograd and executes with zero data copies or OpenCL iGPU fallbacks.
pub fn meshgrid(tensors: &[&Tensor], indexing: MeshgridIndexing) -> FireResult<Vec<Tensor>> {
    let Some(&first) = tensors.first() else {
        return Err(FireError::InvalidArgument(
            "meshgrid(): expects a non-empty list of 0D or 1D tensors".into(),
        ));
    };
    let mut normalized = Vec::with_capacity(tensors.len());
    for (idx, &t) in tensors.iter().enumerate() {
        validate_same_device("meshgrid", first, t)?;
        validate_same_dtype("meshgrid", first, t)?;
        if t.rank() > 1 {
            return Err(FireError::ShapeMismatch(format!(
                "meshgrid(): input {idx} must be 0D or 1D, got shape {}",
                t.shape()
            )));
        }
        normalized.push(if t.rank() == 0 {
            t.unsqueeze(0)?
        } else {
            t.clone()
        });
    }

    let k = normalized.len();
    let mut grid_shape: Vec<usize> = normalized.iter().map(|t| t.dims()[0]).collect();
    let mut axis_map: Vec<usize> = (0..k).collect();
    if indexing == MeshgridIndexing::Xy && k >= 2 {
        grid_shape.swap(0, 1);
        axis_map.swap(0, 1);
    }

    let mut out = Vec::with_capacity(k);
    for (i, t) in normalized.into_iter().enumerate() {
        let target_axis = axis_map[i];
        let mut cur = t;
        for _ in 0..target_axis {
            cur = cur.unsqueeze(0)?;
        }
        for _ in (target_axis + 1)..k {
            cur = cur.unsqueeze(-1)?;
        }
        out.push(cur.expand(&grid_shape)?);
    }
    Ok(out)
}

/// Computes the Cartesian product of 1-D input tensors, matching `torch.cartesian_prod`.
///
/// For a single 1-D tensor `[N]`, returns an independent clone of shape `[N]`. For `K >= 2`
/// 1-D tensors, returns shape `[N_0 * ... * N_{K-1}, K]` via `meshgrid(Ij)` + `stack`,
/// preserving full autograd and native OpenCL iGPU execution (`cpu_fallback_ops == 0`).
pub fn cartesian_prod(tensors: &[&Tensor]) -> FireResult<Tensor> {
    let Some(&first) = tensors.first() else {
        return Err(FireError::InvalidArgument(
            "cartesian_prod(): expects a non-empty list of 1D tensors".into(),
        ));
    };
    for (idx, &t) in tensors.iter().enumerate() {
        if t.rank() != 1 {
            return Err(FireError::ShapeMismatch(format!(
                "cartesian_prod(): input {idx} must be 1D, got shape {}",
                t.shape()
            )));
        }
    }
    if tensors.len() == 1 {
        return first.clone_tensor();
    }

    let grids = meshgrid(tensors, MeshgridIndexing::Ij)?;
    let mut total_rows = 1usize;
    for &t in tensors {
        total_rows = total_rows.checked_mul(t.dims()[0]).ok_or_else(|| {
            FireError::InvalidArgument("cartesian_prod(): output row count overflow".into())
        })?;
    }
    let grid_refs: Vec<&Tensor> = grids.iter().collect();
    let stacked = Tensor::stack(&grid_refs, -1)?;
    stacked.reshape(&[total_rows, tensors.len()])
}

/// Creates a 2-D block-diagonal matrix from 0-D, 1-D, or 2-D tensors, matching
/// `torch.block_diag`.
///
/// Promotes 0-D scalars `[]` to `[1, 1]` and 1-D vectors `[N]` to `[1, N]`. Executes natively on
/// CPU, OpenCL iGPU (`cpu_fallback_ops == 0` via strided device copy), and Meta, with full first-
/// and higher-order autograd.
pub fn block_diag(tensors: &[&Tensor]) -> FireResult<Tensor> {
    let Some(&first) = tensors.first() else {
        return Tensor::zeros(&[1, 0], DType::F32, Device::Cpu);
    };

    let device = first.device();
    let mut common_dtype = first.dtype();
    let mut total_rows = 0usize;
    let mut total_cols = 0usize;
    let mut orig_shapes = Vec::with_capacity(tensors.len());
    let mut spans = Vec::with_capacity(tensors.len());

    for (idx, &t) in tensors.iter().enumerate() {
        validate_same_device("block_diag", first, t)?;
        common_dtype = DType::promote(common_dtype, t.dtype());
        let (r, c) = match t.rank() {
            0 => (1, 1),
            1 => (1, t.dims()[0]),
            2 => (t.dims()[0], t.dims()[1]),
            rank => {
                return Err(FireError::ShapeMismatch(format!(
                    "block_diag(): input {idx} must be 0D, 1D, or 2D, got {rank}D shape {}",
                    t.shape()
                )));
            }
        };
        spans.push((total_rows, r, total_cols, c));
        orig_shapes.push(t.shape().clone());
        total_rows = total_rows.checked_add(r).ok_or_else(|| {
            FireError::InvalidArgument("block_diag(): total row count overflow".into())
        })?;
        total_cols = total_cols.checked_add(c).ok_or_else(|| {
            FireError::InvalidArgument("block_diag(): total column count overflow".into())
        })?;
    }

    let mut promoted = Vec::with_capacity(tensors.len());
    for &t in tensors {
        if t.dtype() == common_dtype {
            promoted.push(t.clone());
        } else if common_dtype.is_complex() && t.dtype().supports_autograd() {
            let target_real = common_dtype.real_dtype();
            if t.dtype().is_complex() {
                let re = t.real()?.to_dtype(target_real)?;
                let im = t.imag()?.to_dtype(target_real)?;
                promoted.push(crate::ops::complex_fft::complex(&re, &im)?);
            } else {
                let re = if t.dtype() == target_real {
                    t.clone()
                } else {
                    t.to_dtype(target_real)?
                };
                let im = Tensor::zeros(re.dims(), target_real, re.device())?;
                promoted.push(crate::ops::complex_fft::complex(&re, &im)?);
            }
        } else if common_dtype.supports_autograd() {
            promoted.push(t.to_dtype(common_dtype)?);
        } else {
            promoted.push(no_grad(|| t.to_dtype(common_dtype))?);
        }
    }

    let raw_out = no_grad(|| -> FireResult<Tensor> {
        let out = Tensor::zeros(&[total_rows, total_cols], common_dtype, device)?;
        for (t, &(r_off, r_len, c_off, c_len)) in promoted.iter().zip(&spans) {
            if r_len == 0 || c_len == 0 {
                continue;
            }
            let block_2d = match t.rank() {
                0 => t.unsqueeze(0)?.unsqueeze(0)?,
                1 => t.unsqueeze(0)?,
                _ => t.clone(),
            };
            let dst = out.narrow(0, r_off, r_len)?.narrow(1, c_off, c_len)?;
            dst.copy_(&block_2d)?;
        }
        Ok(out)
    })?;

    if is_grad_enabled()
        && common_dtype.supports_autograd()
        && promoted.iter().any(Tensor::requires_grad)
    {
        let node = BlockDiagBackward {
            inputs: SavedSlot::new(promoted),
            orig_shapes,
            spans,
        };
        Ok(raw_out.attach_grad_fn(Arc::new(node)))
    } else {
        Ok(raw_out)
    }
}

/// Generates a Vandermonde matrix `[M, N]` from a 1-D tensor `x` of length `M` (where
/// `N = n.unwrap_or(M)`), matching `torch.vander`.
///
/// Columns hold powers `[x^0, x^1, ..., x^{N-1}]` when `increasing = true`, or descending powers
/// `[x^{N-1}, ..., x^1, x^0]` when `increasing = false`. Uses logarithmic-depth non-mutating
/// multiplications and `stack` for floating-point/complex inputs, providing full first- and
/// higher-order autograd (`gradcheck`-verified even at `x = 0.0`) and native OpenCL iGPU execution
/// (`cpu_fallback_ops == 0`).
pub fn vander(x: &Tensor, n: Option<usize>, increasing: bool) -> FireResult<Tensor> {
    if x.rank() != 1 {
        return Err(FireError::ShapeMismatch(format!(
            "vander(): expects a 1D tensor, got shape {}",
            x.shape()
        )));
    }
    let m = x.dims()[0];
    let cols = n.unwrap_or(m);
    let dt = x.dtype();
    let device = x.device();

    if dt.is_floating_point() || dt.is_complex() {
        if cols == 0 {
            return Tensor::zeros(&[m, 0], dt, device);
        }
        if cols == 1 {
            return Tensor::ones(&[m, 1], dt, device);
        }
        let mut powers: Vec<Tensor> = Vec::with_capacity(cols);
        powers.push(Tensor::ones(&[m], dt, device)?);
        powers.push(x.clone());
        for k in 2..cols {
            let half = k / 2;
            let p = powers[half].mul(&powers[k - half])?;
            powers.push(p);
        }
        if !increasing {
            powers.reverse();
        }
        let col_refs: Vec<&Tensor> = powers.iter().collect();
        return Tensor::stack(&col_refs, 1);
    }

    if !matches!(
        dt,
        DType::I8 | DType::U8 | DType::I32 | DType::I64 | DType::Bool
    ) {
        return Err(FireError::DTypeMismatch(format!(
            "vander(): unsupported dtype {dt}"
        )));
    }
    let out_dtype = DType::I64;
    let out_shape = Shape::try_new(&[m, cols])?;
    if device == Device::Meta || m == 0 || cols == 0 {
        return Tensor::zeros(out_shape.dims(), out_dtype, device);
    }

    crate::record_host_fallback(device);
    let xs = decode_bytes_to_i64(&x.to_bytes()?, dt)?;
    let total = out_shape.checked_numel()?;
    let mut bytes = Vec::with_capacity(checked_byte_len(total, out_dtype)?);
    let mut row_pows = vec![1i64; cols];
    for &xv in &xs {
        let mut acc = 1i64;
        for slot in &mut row_pows {
            *slot = acc;
            acc = acc.wrapping_mul(xv);
        }
        if increasing {
            for &val in &row_pows {
                let (pat, w) = encode_scalar_i64(val, out_dtype);
                bytes.extend_from_slice(&pat[..w]);
            }
        } else {
            for &val in row_pows.iter().rev() {
                let (pat, w) = encode_scalar_i64(val, out_dtype);
                bytes.extend_from_slice(&pat[..w]);
            }
        }
    }
    Tensor::from_bytes(&bytes, &[m, cols], out_dtype, device)
}

// ============================================================================
// Tensor Convenience Methods
// ============================================================================

impl Tensor {
    /// Batched pairwise p-norm distance matching `torch.cdist`.
    pub fn cdist(&self, other: &Tensor, p: f64) -> FireResult<Self> {
        cdist(self, other, p)
    }

    /// Generalized differentiable tensor contraction matching `torch.tensordot`.
    pub fn tensordot(&self, other: &Tensor, dims: TensordotDims) -> FireResult<Self> {
        tensordot(self, other, dims)
    }

    /// Binary search along the innermost dimension of `self`, matching `torch.searchsorted`.
    pub fn searchsorted(&self, values: &Tensor, out_int32: bool, right: bool) -> FireResult<Self> {
        searchsorted(self, values, out_int32, right)
    }

    /// Bucketizes elements of `self` into 1-D sorted `boundaries`, matching `torch.bucketize`.
    pub fn bucketize(&self, boundaries: &Tensor, out_int32: bool, right: bool) -> FireResult<Self> {
        bucketize(self, boundaries, out_int32, right)
    }

    /// Uniform 1-D histogram matching `torch.histc`.
    pub fn histc(&self, bins: usize, min: f64, max: f64) -> FireResult<Self> {
        histc(self, bins, min, max)
    }

    /// General 1-D histogram `(hist, bin_edges)` matching `torch.histogram`.
    pub fn histogram(
        &self,
        bins: HistogramBins<'_>,
        range: Option<(f64, f64)>,
        weight: Option<&Tensor>,
        density: bool,
    ) -> FireResult<(Self, Self)> {
        histogram(self, bins, range, weight, density)
    }

    /// Elementwise set membership matching `torch.isin`.
    pub fn isin(
        &self,
        test_elements: &Tensor,
        assume_unique: bool,
        invert: bool,
    ) -> FireResult<Self> {
        isin(self, test_elements, assume_unique, invert)
    }

    /// Coordinate grid builder matching `torch.meshgrid`.
    pub fn meshgrid(tensors: &[&Tensor], indexing: MeshgridIndexing) -> FireResult<Vec<Self>> {
        meshgrid(tensors, indexing)
    }

    /// Cartesian product of 1-D tensors matching `torch.cartesian_prod`.
    pub fn cartesian_prod(tensors: &[&Tensor]) -> FireResult<Self> {
        cartesian_prod(tensors)
    }

    /// Block-diagonal matrix builder matching `torch.block_diag`.
    pub fn block_diag(tensors: &[&Tensor]) -> FireResult<Self> {
        block_diag(tensors)
    }

    /// Vandermonde matrix builder matching `torch.vander`.
    pub fn vander(&self, n: Option<usize>, increasing: bool) -> FireResult<Self> {
        vander(self, n, increasing)
    }
}

// ============================================================================
// Comprehensive Unit Tests (F64 gradcheck, Edge Cases, Meta & OpenCL iGPU)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autograd::grad_ext;
    use crate::ops::gradcheck::{gradcheck, GradcheckConfig};

    fn assert_close_f32(label: &str, got: &[f32], expected: &[f32], tol: f32) {
        assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
        for (i, (&a, &b)) in got.iter().zip(expected).enumerate() {
            assert!(
                (a - b).abs() <= tol,
                "{label}[{i}]: got {a}, expected {b} (diff={}, tol={tol})",
                (a - b).abs()
            );
        }
    }

    fn assert_close_f64(label: &str, got: &[f64], expected: &[f64], tol: f64) {
        assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
        for (i, (&a, &b)) in got.iter().zip(expected).enumerate() {
            assert!(
                (a - b).abs() <= tol,
                "{label}[{i}]: got {a}, expected {b} (diff={}, tol={tol})",
                (a - b).abs()
            );
        }
    }

    // ------------------------------------------------------------------------
    // 1. cdist tests + F64 gradcheck
    // ------------------------------------------------------------------------

    #[test]
    fn cdist_forward_norms_and_gradcheck_f64() -> FireResult<()> {
        let x1 = Tensor::from_f64(
            &[0.3, -1.2, 0.7, 1.5, 0.4, -0.6, -0.8, 1.1, 0.2],
            &[3, 3],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        let x2 = Tensor::from_f64(&[-0.5, 0.9, -0.4, 2.1, -0.3, 1.3], &[2, 3], Device::Cpu)?
            .with_requires_grad(true);

        // Verify analytical values for p = 0, 1, 2, inf.
        let d0 = cdist(&x1, &x2, 0.0)?;
        assert_eq!(d0.dims(), &[3, 2]);
        assert_close_f64("cdist.p0", &d0.to_f64_vec()?, &[3.0; 6], 1e-12);

        let d2 = cdist(&x1, &x2, 2.0)?;
        let expected_d2_00 =
            ((0.3f64 + 0.5).powi(2) + (-1.2f64 - 0.9).powi(2) + (0.7f64 + 0.4).powi(2)).sqrt();
        assert!((d2.to_f64_vec()?[0] - expected_d2_00).abs() < 1e-12);

        let cfg = GradcheckConfig::default();
        for p in [1.0, 2.0, 1.5, 3.0, f64::INFINITY] {
            gradcheck(|ins| cdist(&ins[0], &ins[1], p), &[&x1, &x2], cfg)?;
        }

        // Batched broadcast gradcheck: [2, 1, 3, 2] x [1, 3, 2, 2] -> [2, 3, 3, 2]
        let bx1 = Tensor::from_f64(
            &[
                0.2, -0.7, 1.3, 0.4, -0.9, 1.1, -0.3, 0.8, 0.5, -1.4, 1.7, 0.1,
            ],
            &[2, 1, 3, 2],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        let bx2 = Tensor::from_f64(
            &[
                -1.1, 0.6, 0.9, -0.2, -0.4, 1.5, 1.8, -0.8, 0.1, 0.3, -1.2, -0.5,
            ],
            &[1, 3, 2, 2],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        let bd = cdist(&bx1, &bx2, 2.0)?;
        assert_eq!(bd.dims(), &[2, 3, 3, 2]);
        gradcheck(|ins| cdist(&ins[0], &ins[1], 2.0), &[&bx1, &bx2], cfg)?;

        // Self-distance with zero diagonal must produce finite zero-guarded gradients.
        let sx =
            Tensor::from_f64(&[0.0, 1.0, 2.0, 4.0], &[2, 2], Device::Cpu)?.with_requires_grad(true);
        let sd = cdist(&sx, &sx, 2.0)?;
        sd.sum_dims(&[], false)?.backward()?;
        let sg = sx.grad().expect("self cdist grad").to_f64_vec()?;
        assert!(
            sg.iter().all(|v| v.is_finite()),
            "non-finite self-cdist grad: {sg:?}"
        );

        // Higher-order `create_graph = true` verification for cdist (p = 2.0, 1.5, 3.0)
        // Verify 2nd derivative via central finite difference of first-order gradients.
        for p in [2.0, 1.5, 3.0] {
            let hx1 = Tensor::from_f64(&[0.4, -0.9, 1.2, -0.3], &[2, 2], Device::Cpu)?
                .with_requires_grad(true);
            let hx2 = Tensor::from_f64(&[-0.6, 0.5, 0.2, -1.1], &[2, 2], Device::Cpu)?
                .with_requires_grad(true);
            let w = Tensor::from_f64(&[1.1, -0.7, 0.5, 1.3], &[2, 2], Device::Cpu)?;
            let g1 = grad_ext(
                &[cdist(&hx1, &hx2, p)?.mul(&w)?.sum_dims(&[], false)?],
                &[hx1.clone(), hx2.clone()],
                None,
                false,
                true,
                false,
            )?;
            let g1_x1 = g1[0].clone().expect("cdist g1_x1");
            assert!(g1_x1.requires_grad(), "cdist(p={p}) g1 must require grad");
            let v = Tensor::from_f64(&[0.8, -0.4, 1.2, 0.6], &[2, 2], Device::Cpu)?;
            let g2 = grad_ext(
                &[g1_x1.mul(&v)?.sum_dims(&[], false)?],
                std::slice::from_ref(&hx1),
                None,
                false,
                false,
                false,
            )?[0]
                .clone()
                .expect("cdist g2_x1")
                .to_f64_vec()?;

            // Finite-difference check on scalar functional f(x1) = <dL/dx1(x1), v>.
            let eps = 1e-6_f64;
            let base = hx1.to_f64_vec()?;
            let mut num_g2 = vec![0.0_f64; 4];
            for idx in 0..4 {
                let mut plus = base.clone();
                let mut minus = base.clone();
                plus[idx] += eps;
                minus[idx] -= eps;
                let eval_f = |vals: &[f64]| -> FireResult<f64> {
                    let tx1 =
                        Tensor::from_f64(vals, &[2, 2], Device::Cpu)?.with_requires_grad(true);
                    let tx2 = hx2.detach();
                    let g = grad_ext(
                        &[cdist(&tx1, &tx2, p)?.mul(&w)?.sum_dims(&[], false)?],
                        std::slice::from_ref(&tx1),
                        None,
                        false,
                        false,
                        false,
                    )?[0]
                        .clone()
                        .expect("fd g1");
                    Ok(g.mul(&v)?.sum_dims(&[], false)?.to_f64_vec()?[0])
                };
                num_g2[idx] = (eval_f(&plus)? - eval_f(&minus)?) / (2.0 * eps);
            }
            assert_close_f64(&format!("cdist(p={p}).create_graph.g2"), &g2, &num_g2, 1e-5);
        }

        // Meta device shape inference.
        let m1 = Tensor::zeros(&[2, 1, 4, 3], DType::F32, Device::Meta)?;
        let m2 = Tensor::zeros(&[1, 5, 7, 3], DType::F32, Device::Meta)?;
        let mout = cdist(&m1, &m2, 2.0)?;
        assert_eq!(mout.dims(), &[2, 5, 4, 7]);
        assert_eq!(mout.device(), Device::Meta);
        Ok(())
    }

    // ------------------------------------------------------------------------
    // 2. tensordot tests + F64 gradcheck
    // ------------------------------------------------------------------------

    #[test]
    fn tensordot_modes_edge_cases_and_gradcheck_f64() -> FireResult<()> {
        let cfg = GradcheckConfig::default();

        // Standard count = 2 contraction: [2, 3, 4] x [3, 4, 5] -> [2, 5]
        let a = Tensor::from_f64(
            &(0..24).map(|i| (i as f64) * 0.13 - 1.1).collect::<Vec<_>>(),
            &[2, 3, 4],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        let b = Tensor::from_f64(
            &(0..60).map(|i| (i as f64) * 0.07 - 1.5).collect::<Vec<_>>(),
            &[3, 4, 5],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        let out = tensordot(&a, &b, TensordotDims::Count(2))?;
        let ref_ein = crate::ops::scan_einsum::einsum("ijk,jkl->il", &[&a, &b])?;
        assert_eq!(out.dims(), &[2, 5]);
        assert_close_f64(
            "tensordot.count2",
            &out.to_f64_vec()?,
            &ref_ein.to_f64_vec()?,
            1e-11,
        );
        gradcheck(
            |ins| tensordot(&ins[0], &ins[1], TensordotDims::Count(2)),
            &[&a, &b],
            cfg,
        )?;

        // Explicit negative & reordered axes: [2, 3, 4] x [4, 2, 5] contracting (2, 0) with (0, 1) -> [3, 5]
        let c = Tensor::from_f64(
            &(0..40).map(|i| (i as f64) * 0.11 - 0.8).collect::<Vec<_>>(),
            &[4, 2, 5],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        let out_ax = tensordot(&a, &c, TensordotDims::Axes(vec![-1, 0], vec![0, -2]))?;
        let ref_ax = crate::ops::scan_einsum::einsum("ijk,kil->jl", &[&a, &c])?;
        assert_eq!(out_ax.dims(), &[3, 5]);
        assert_close_f64(
            "tensordot.axes",
            &out_ax.to_f64_vec()?,
            &ref_ax.to_f64_vec()?,
            1e-11,
        );
        gradcheck(
            |ins| {
                tensordot(
                    &ins[0],
                    &ins[1],
                    TensordotDims::Axes(vec![-1, 0], vec![0, -2]),
                )
            },
            &[&a, &c],
            cfg,
        )?;

        // Outer product (Count(0)): [2, 3] x [4] -> [2, 3, 4]
        let u = Tensor::from_f64(&[1.0, -2.0, 0.5, 3.0, -1.5, 2.5], &[2, 3], Device::Cpu)?
            .with_requires_grad(true);
        let v =
            Tensor::from_f64(&[0.5, -1.0, 2.0, 1.5], &[4], Device::Cpu)?.with_requires_grad(true);
        let outer = tensordot(&u, &v, TensordotDims::Count(0))?;
        let ref_outer = crate::ops::scan_einsum::einsum("ij,k->ijk", &[&u, &v])?;
        assert_eq!(outer.dims(), &[2, 3, 4]);
        assert_close_f64(
            "tensordot.outer",
            &outer.to_f64_vec()?,
            &ref_outer.to_f64_vec()?,
            1e-12,
        );
        gradcheck(
            |ins| tensordot(&ins[0], &ins[1], TensordotDims::Count(0)),
            &[&u, &v],
            cfg,
        )?;

        // Full contraction to 0-D scalar: [2, 3] x [2, 3] -> []
        let w = Tensor::from_f64(&[0.4, 1.2, -0.7, 0.3, 2.1, -0.5], &[2, 3], Device::Cpu)?
            .with_requires_grad(true);
        let scalar = tensordot(&u, &w, TensordotDims::Count(2))?;
        assert_eq!(scalar.dims(), &[] as &[usize]);
        gradcheck(
            |ins| tensordot(&ins[0], &ins[1], TensordotDims::Count(2)),
            &[&u, &w],
            cfg,
        )?;

        // Error checks: duplicate dim, shape mismatch, rank overflow, mismatched axes lengths.
        assert!(tensordot(&a, &b, TensordotDims::Axes(vec![0, 0], vec![0, 1])).is_err());
        assert!(tensordot(&a, &b, TensordotDims::Axes(vec![0], vec![0, 1])).is_err());
        assert!(tensordot(&a, &b, TensordotDims::Count(4)).is_err());
        assert!(tensordot(&a, &b, TensordotDims::Count(1)).is_err()); // 4 != 3
        Ok(())
    }

    // ------------------------------------------------------------------------
    // 3. searchsorted & bucketize
    // ------------------------------------------------------------------------

    #[test]
    fn searchsorted_and_bucketize_edge_cases() -> FireResult<()> {
        let seq = Tensor::from_f32(&[1.0, 3.0, 5.0, 7.0], &[4], Device::Cpu)?;
        let vals = Tensor::from_f32(&[0.0, 1.0, 3.0, 4.0, 7.0, 9.0, f32::NAN], &[7], Device::Cpu)?;

        let left_i64 = searchsorted(&seq, &vals, false, false)?;
        assert_eq!(left_i64.dtype(), DType::I64);
        assert_eq!(left_i64.to_i64_vec()?, vec![0, 0, 1, 2, 3, 4, 4]);

        let right_i32 = searchsorted(&seq, &vals, true, true)?;
        assert_eq!(right_i32.dtype(), DType::I32);
        assert_eq!(right_i32.to_i32_vec()?, vec![0, 1, 2, 2, 4, 4, 4]);

        // 2-D batched searchsorted.
        let seq2d = Tensor::from_f32(&[1.0, 3.0, 5.0, 2.0, 4.0, 6.0], &[2, 3], Device::Cpu)?;
        let vals2d = Tensor::from_f32(&[3.0, 0.0, 4.0, 7.0], &[2, 2], Device::Cpu)?;
        let out2d = searchsorted(&seq2d, &vals2d, false, false)?;
        assert_eq!(out2d.dims(), &[2, 2]);
        assert_eq!(out2d.to_i64_vec()?, vec![1, 0, 1, 3]);

        // bucketize delegates to 1-D searchsorted and rejects 2-D boundaries.
        let b_out = bucketize(&vals, &seq, true, true)?;
        assert_eq!(b_out.dtype(), DType::I32);
        assert_eq!(b_out.to_i32_vec()?, vec![0, 1, 2, 2, 4, 4, 4]);
        assert!(bucketize(&vals2d, &seq2d, false, false).is_err());

        // Meta device.
        let m_seq = Tensor::zeros(&[5], DType::F32, Device::Meta)?;
        let m_val = Tensor::zeros(&[2, 3], DType::F32, Device::Meta)?;
        let m_res = bucketize(&m_val, &m_seq, true, false)?;
        assert_eq!(m_res.dims(), &[2, 3]);
        assert_eq!(m_res.dtype(), DType::I32);
        Ok(())
    }

    // ------------------------------------------------------------------------
    // 4. histc & histogram
    // ------------------------------------------------------------------------

    #[test]
    fn histc_and_histogram_modes_and_errors() -> FireResult<()> {
        let x = Tensor::from_f32(&[1.0, 2.0, 1.0, 4.0], &[4], Device::Cpu)?;
        let hc = histc(&x, 4, 0.0, 4.0)?;
        assert_eq!(hc.dims(), &[4]);
        assert_close_f32("histc", &hc.to_f32_vec()?, &[0.0, 2.0, 1.0, 1.0], 1e-6);

        // Auto-range histc when min == max == 0.0.
        let hc_auto = histc(&x, 3, 0.0, 0.0)?;
        assert_close_f32("histc.auto", &hc_auto.to_f32_vec()?, &[2.0, 1.0, 1.0], 1e-6);

        // General histogram with uniform bins, weights, and density.
        let weights = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[4], Device::Cpu)?;
        let (h_w, edges) = histogram(
            &x,
            HistogramBins::Count(2),
            Some((0.0, 4.0)),
            Some(&weights),
            false,
        )?;
        assert_eq!(h_w.dims(), &[2]);
        assert_eq!(edges.dims(), &[3]);
        assert_close_f32(
            "histogram.edges",
            &edges.to_f32_vec()?,
            &[0.0, 2.0, 4.0],
            1e-6,
        );
        assert_close_f32("histogram.weighted", &h_w.to_f32_vec()?, &[4.0, 6.0], 1e-6);

        // Explicit non-uniform bin_edges with density = true (integral = 1.0).
        let custom_edges = Tensor::from_f32(&[0.0, 1.5, 4.0], &[3], Device::Cpu)?;
        let (h_d, e_d) = histogram(&x, HistogramBins::Edges(&custom_edges), None, None, true)?;
        assert_close_f32(
            "histogram.custom_edges",
            &e_d.to_f32_vec()?,
            &[0.0, 1.5, 4.0],
            1e-6,
        );
        let hd_vals = h_d.to_f32_vec()?;
        let integral = hd_vals[0] * 1.5 + hd_vals[1] * 2.5;
        assert!((integral - 1.0).abs() < 1e-5, "density integral={integral}");

        // Invalid range + explicit edges rejected.
        assert!(histogram(
            &x,
            HistogramBins::Edges(&custom_edges),
            Some((0.0, 4.0)),
            None,
            false
        )
        .is_err());
        assert!(histc(&x, 0, 0.0, 1.0).is_err());
        Ok(())
    }

    // ------------------------------------------------------------------------
    // 5. isin
    // ------------------------------------------------------------------------

    #[test]
    fn isin_normal_invert_empty_and_nan() -> FireResult<()> {
        let elems = Tensor::from_i32(&[1, 2, 3, 4, 5, 6], &[2, 3], Device::Cpu)?;
        let test = Tensor::from_i32(&[2, 4, 6], &[3], Device::Cpu)?;

        let mask = isin(&elems, &test, false, false)?;
        assert_eq!(mask.dtype(), DType::Bool);
        assert_eq!(mask.dims(), &[2, 3]);
        assert_eq!(
            mask.to_bool_vec()?,
            vec![false, true, false, true, false, true]
        );

        let inv = isin(&elems, &test, true, true)?;
        assert_eq!(
            inv.to_bool_vec()?,
            vec![true, false, true, false, true, false]
        );

        let empty_test = Tensor::zeros(&[0], DType::I32, Device::Cpu)?;
        assert_eq!(
            isin(&elems, &empty_test, false, false)?.to_bool_vec()?,
            vec![false; 6]
        );
        assert_eq!(
            isin(&elems, &empty_test, false, true)?.to_bool_vec()?,
            vec![true; 6]
        );

        // NaN != NaN per IEEE-754 / PyTorch parity.
        let f_elems = Tensor::from_f32(&[f32::NAN, -0.0, 2.0], &[3], Device::Cpu)?;
        let f_test = Tensor::from_f32(&[f32::NAN, 0.0], &[2], Device::Cpu)?;
        assert_eq!(
            isin(&f_elems, &f_test, false, false)?.to_bool_vec()?,
            vec![false, true, false]
        );
        Ok(())
    }

    // ------------------------------------------------------------------------
    // 6. meshgrid & cartesian_prod
    // ------------------------------------------------------------------------

    #[test]
    fn meshgrid_and_cartesian_prod_zero_copy_and_gradcheck() -> FireResult<()> {
        let x = Tensor::from_f64(&[1.0, 2.0, 3.0], &[3], Device::Cpu)?.with_requires_grad(true);
        let y = Tensor::from_f64(&[4.0, 5.0], &[2], Device::Cpu)?.with_requires_grad(true);
        let z = Tensor::from_f64(&[6.0, 7.0], &[2], Device::Cpu)?.with_requires_grad(true);

        let ij = meshgrid(&[&x, &y], MeshgridIndexing::Ij)?;
        assert_eq!(ij.len(), 2);
        assert_eq!(ij[0].dims(), &[3, 2]);
        assert_eq!(ij[1].dims(), &[3, 2]);
        assert!(ij[0].is_view() && ij[0].storage_id() == x.storage_id());
        assert!(ij[1].is_view() && ij[1].storage_id() == y.storage_id());
        assert_close_f64(
            "meshgrid.ij.0",
            &ij[0].to_f64_vec()?,
            &[1.0, 1.0, 2.0, 2.0, 3.0, 3.0],
            1e-12,
        );
        assert_close_f64(
            "meshgrid.ij.1",
            &ij[1].to_f64_vec()?,
            &[4.0, 5.0, 4.0, 5.0, 4.0, 5.0],
            1e-12,
        );

        let xy = meshgrid(&[&x, &y, &z], MeshgridIndexing::Xy)?;
        assert_eq!(xy[0].dims(), &[2, 3, 2]);
        assert_eq!(xy[1].dims(), &[2, 3, 2]);
        assert_eq!(xy[2].dims(), &[2, 3, 2]);

        // Single tensor meshgrid (even with Xy) has shape [3].
        let single = meshgrid(&[&x], MeshgridIndexing::Xy)?;
        assert_eq!(single.len(), 1);
        assert_eq!(single[0].dims(), &[3]);

        let cfg = GradcheckConfig::default();
        gradcheck(
            |ins| {
                let gs = meshgrid(&[&ins[0], &ins[1]], MeshgridIndexing::Xy)?;
                gs[0].mul(&gs[1])
            },
            &[&x, &y],
            cfg,
        )?;

        // cartesian_prod: 1 tensor -> clone [N]; 2 tensors -> [N*M, 2].
        let cp1 = cartesian_prod(&[&x])?;
        assert_eq!(cp1.dims(), &[3]);
        assert_ne!(cp1.storage_id(), x.storage_id());
        assert_close_f64(
            "cartesian_prod.1",
            &cp1.to_f64_vec()?,
            &[1.0, 2.0, 3.0],
            1e-12,
        );

        let cp2 = cartesian_prod(&[&x, &y])?;
        assert_eq!(cp2.dims(), &[6, 2]);
        assert_close_f64(
            "cartesian_prod.2",
            &cp2.to_f64_vec()?,
            &[1.0, 4.0, 1.0, 5.0, 2.0, 4.0, 2.0, 5.0, 3.0, 4.0, 3.0, 5.0],
            1e-12,
        );
        gradcheck(|ins| cartesian_prod(&[&ins[0], &ins[1]]), &[&x, &y], cfg)?;

        // A10-B M6: 0-D scalar inputs accepted by meshgrid (normalized via unsqueeze(0)),
        // while cartesian_prod still rejects 0-D inputs cleanly.
        let s0 = Tensor::from_f64(&[9.0], &[], Device::Cpu)?.with_requires_grad(true);
        let mg0_single = meshgrid(&[&s0], MeshgridIndexing::Ij)?;
        assert_eq!(mg0_single.len(), 1);
        assert_eq!(mg0_single[0].dims(), &[1]);
        assert_close_f64(
            "meshgrid.0d.single",
            &mg0_single[0].to_f64_vec()?,
            &[9.0],
            1e-12,
        );

        let mg0_ij = meshgrid(&[&s0, &y], MeshgridIndexing::Ij)?;
        assert_eq!(mg0_ij[0].dims(), &[1, 2]);
        assert_eq!(mg0_ij[1].dims(), &[1, 2]);
        assert_close_f64(
            "meshgrid.0d.ij.0",
            &mg0_ij[0].to_f64_vec()?,
            &[9.0, 9.0],
            1e-12,
        );
        assert_close_f64(
            "meshgrid.0d.ij.1",
            &mg0_ij[1].to_f64_vec()?,
            &[4.0, 5.0],
            1e-12,
        );

        let mg0_xy = meshgrid(&[&s0, &y], MeshgridIndexing::Xy)?;
        assert_eq!(mg0_xy[0].dims(), &[2, 1]);
        assert_eq!(mg0_xy[1].dims(), &[2, 1]);
        gradcheck(
            |ins| {
                let gs = meshgrid(&[&ins[0], &ins[1]], MeshgridIndexing::Ij)?;
                gs[0].mul(&gs[1])
            },
            &[&s0, &y],
            cfg,
        )?;
        assert!(cartesian_prod(&[&s0, &y]).is_err());

        // Error checks: empty list, non-1D input.
        assert!(meshgrid(&[], MeshgridIndexing::Ij).is_err());
        assert!(cartesian_prod(&[]).is_err());
        let mat = Tensor::zeros(&[2, 2], DType::F32, Device::Cpu)?;
        assert!(meshgrid(&[&mat], MeshgridIndexing::Ij).is_err());
        assert!(cartesian_prod(&[&mat]).is_err());
        Ok(())
    }

    // ------------------------------------------------------------------------
    // 7. block_diag
    // ------------------------------------------------------------------------

    #[test]
    fn block_diag_0d_1d_2d_empty_and_gradcheck() -> FireResult<()> {
        let empty = block_diag(&[])?;
        assert_eq!(empty.dims(), &[1, 0]);
        assert_eq!(empty.dtype(), DType::F32);

        let s0 = Tensor::from_f64(&[5.0], &[], Device::Cpu)?.with_requires_grad(true);
        let v1 = Tensor::from_f64(&[1.0, 2.0], &[2], Device::Cpu)?.with_requires_grad(true);
        let m2 =
            Tensor::from_f64(&[3.0, 4.0, 6.0, 7.0], &[2, 2], Device::Cpu)?.with_requires_grad(true);

        let bd = block_diag(&[&s0, &v1, &m2])?;
        assert_eq!(bd.dims(), &[4, 5]);
        let expected = [
            5.0, 0.0, 0.0, 0.0, 0.0, // s0 -> [1, 1]
            0.0, 1.0, 2.0, 0.0, 0.0, // v1 -> [1, 2]
            0.0, 0.0, 0.0, 3.0, 4.0, // m2 row 0
            0.0, 0.0, 0.0, 6.0, 7.0, // m2 row 1
        ];
        assert_close_f64("block_diag.mixed", &bd.to_f64_vec()?, &expected, 1e-12);

        let cfg = GradcheckConfig::default();
        gradcheck(
            |ins| block_diag(&[&ins[0], &ins[1], &ins[2]]),
            &[&s0, &v1, &m2],
            cfg,
        )?;

        // Higher-order autograd (`create_graph = true`).
        let x2 = Tensor::from_f64(&[2.0, 3.0], &[2], Device::Cpu)?.with_requires_grad(true);
        let bd2 = block_diag(&[&x2, &x2])?;
        let loss = bd2.mul(&bd2)?.sum_dims(&[], false)?; // 2 * (x0^2 + x1^2)
        let g1 = grad_ext(&[loss], std::slice::from_ref(&x2), None, false, true, false)?[0]
            .clone()
            .expect("g1");
        assert_close_f64("block_diag.g1", &g1.to_f64_vec()?, &[8.0, 12.0], 1e-10);
        let g2 = grad_ext(
            &[g1.sum_dims(&[], false)?],
            &[x2],
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .expect("g2");
        assert_close_f64("block_diag.g2", &g2.to_f64_vec()?, &[4.0, 4.0], 1e-10);

        // A10-B M4: Complex64 / Complex128 & mixed float+complex preserve autograd
        let re1 = Tensor::from_f32(&[1.0, 2.0], &[2], Device::Cpu)?.with_requires_grad(true);
        let im1 = Tensor::from_f32(&[3.0, -4.0], &[2], Device::Cpu)?.with_requires_grad(true);
        let c64 = crate::ops::complex_fft::complex(&re1, &im1)?;
        let f32_blk = Tensor::from_f32(&[5.0, 6.0], &[1, 2], Device::Cpu)?.with_requires_grad(true);
        let bd_c = block_diag(&[&c64, &f32_blk])?;
        assert_eq!(bd_c.dtype(), DType::Complex64);
        assert_eq!(bd_c.dims(), &[2, 4]);
        assert!(bd_c.requires_grad());
        bd_c.real()?.sum_dims(&[], false)?.backward()?;
        assert_close_f32(
            "block_diag.c64.re",
            &re1.grad().expect("re1 grad").to_f32_vec()?,
            &[1.0, 1.0],
            1e-6,
        );
        assert_close_f32(
            "block_diag.c64.im",
            &im1.grad().expect("im1 grad").to_f32_vec()?,
            &[0.0, 0.0],
            1e-6,
        );
        assert_close_f32(
            "block_diag.c64.f32",
            &f32_blk.grad().expect("f32_blk grad").to_f32_vec()?,
            &[1.0, 1.0],
            1e-6,
        );

        let re2 = Tensor::from_f64(&[2.0], &[1], Device::Cpu)?.with_requires_grad(true);
        let im2 = Tensor::from_f64(&[-3.0], &[1], Device::Cpu)?.with_requires_grad(true);
        let c128 = crate::ops::complex_fft::complex(&re2, &im2)?;
        let bd_c128 = block_diag(&[&c128])?;
        assert_eq!(bd_c128.dtype(), DType::Complex128);
        assert!(bd_c128.requires_grad());
        bd_c128.imag()?.sum_dims(&[], false)?.backward()?;
        assert_close_f64(
            "block_diag.c128.im",
            &im2.grad().expect("im2 grad").to_f64_vec()?,
            &[1.0],
            1e-12,
        );

        // 3-D tensor rejected.
        let t3 = Tensor::zeros(&[2, 2, 2], DType::F32, Device::Cpu)?;
        assert!(block_diag(&[&t3]).is_err());
        Ok(())
    }

    // ------------------------------------------------------------------------
    // 8. vander
    // ------------------------------------------------------------------------

    #[test]
    fn vander_increasing_decreasing_int_zero_and_gradcheck() -> FireResult<()> {
        let x =
            Tensor::from_f64(&[-2.0, 0.0, 1.5, 3.0], &[4], Device::Cpu)?.with_requires_grad(true);

        // Default N = M = 4, decreasing.
        let v_dec = vander(&x, None, false)?;
        assert_eq!(v_dec.dims(), &[4, 4]);
        assert_close_f64(
            "vander.dec",
            &v_dec.to_f64_vec()?,
            &[
                -8.0, 4.0, -2.0, 1.0, // (-2)^3..0
                0.0, 0.0, 0.0, 1.0, // 0^3..0 (0^0 = 1)
                3.375, 2.25, 1.5, 1.0, // 1.5^3..0
                27.0, 9.0, 3.0, 1.0, // 3^3..0
            ],
            1e-12,
        );

        // Explicit N = 5, increasing.
        let v_inc = vander(&x, Some(5), true)?;
        assert_eq!(v_inc.dims(), &[4, 5]);
        assert_close_f64(
            "vander.inc.row0",
            &v_inc.to_f64_vec()?[..5],
            &[1.0, -2.0, 4.0, -8.0, 16.0],
            1e-12,
        );

        let cfg = GradcheckConfig::default();
        gradcheck(|ins| vander(&ins[0], None, false), &[&x], cfg)?;
        gradcheck(|ins| vander(&ins[0], Some(5), true), &[&x], cfg)?;
        gradcheck(|ins| vander(&ins[0], Some(1), false), &[&x], cfg)?;

        // Edge cases: N = 0, empty input, integer input, non-1D rejected.
        let v0 = vander(&x, Some(0), false)?;
        assert_eq!(v0.dims(), &[4, 0]);
        let empty = Tensor::zeros(&[0], DType::F32, Device::Cpu)?;
        assert_eq!(vander(&empty, Some(3), true)?.dims(), &[0, 3]);

        let xi = Tensor::from_i64(&[1, 2, 3], &[3], Device::Cpu)?;
        let vi = vander(&xi, Some(3), false)?;
        assert_eq!(vi.dtype(), DType::I64);
        assert_eq!(vi.to_i64_vec()?, vec![1, 1, 1, 4, 2, 1, 9, 3, 1]);

        // A10-B M5: All integer/bool inputs (I8, U8, I32, I64, Bool) promote to I64
        let xi8 = Tensor::from_i8(&[10, 20], &[2], Device::Cpu)?;
        let vi8 = vander(&xi8, Some(3), false)?;
        assert_eq!(vi8.dtype(), DType::I64);
        assert_eq!(vi8.to_i64_vec()?, vec![100, 10, 1, 400, 20, 1]);

        let xu8 = Tensor::from_bytes(&[16u8, 20u8], &[2], DType::U8, Device::Cpu)?;
        let vu8 = vander(&xu8, Some(3), true)?;
        assert_eq!(vu8.dtype(), DType::I64);
        assert_eq!(vu8.to_i64_vec()?, vec![1, 16, 256, 1, 20, 400]);

        let xi32 = Tensor::from_i32(&[1000, 2000], &[2], Device::Cpu)?;
        let vi32 = vander(&xi32, Some(4), false)?;
        assert_eq!(vi32.dtype(), DType::I64);
        assert_eq!(
            vi32.to_i64_vec()?,
            vec![
                1_000_000_000,
                1_000_000,
                1000,
                1,
                8_000_000_000,
                4_000_000,
                2000,
                1
            ]
        );

        let xb = Tensor::from_bool(&[false, true], &[2], Device::Cpu)?;
        let vb = vander(&xb, Some(3), true)?;
        assert_eq!(vb.dtype(), DType::I64);
        assert_eq!(vb.to_i64_vec()?, vec![1, 0, 0, 1, 1, 1]);

        let m2d = Tensor::zeros(&[2, 2], DType::F32, Device::Cpu)?;
        assert!(vander(&m2d, None, false).is_err());
        Ok(())
    }

    // ------------------------------------------------------------------------
    // 9. Live OpenCL iGPU Zero-Fallback Parity Suite (`cpu_fallback_ops == 0`)
    // ------------------------------------------------------------------------

    #[test]
    fn group20_search_grid_ops_igpu_zero_fallback() -> FireResult<()> {
        if !fire_backend::igpu_is_available() {
            return Ok(());
        }
        let dev = Device::Igpu;

        let x1_cpu = Tensor::from_f32(&[0.5, -1.0, 2.0, 1.5, 0.25, -0.5], &[2, 3], Device::Cpu)?;
        let x2_cpu = Tensor::from_f32(&[-0.5, 0.5, 1.0, 2.5, -1.5, 0.0], &[2, 3], Device::Cpu)?;
        let a_cpu = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], Device::Cpu)?;
        let b_cpu = Tensor::from_f32(&[0.5, -1.0, 2.0, 1.5, -0.5, 1.0], &[3, 2], Device::Cpu)?;
        let seq_cpu = Tensor::from_f32(&[1.0, 3.0, 5.0, 7.0], &[4], Device::Cpu)?;
        let vals_cpu = Tensor::from_f32(&[0.5, 3.0, 5.5, 8.0], &[4], Device::Cpu)?;
        let hist_in_cpu = Tensor::from_f32(&[0.5, 1.5, 1.7, 3.9], &[4], Device::Cpu)?;
        let test_set_cpu = Tensor::from_f32(&[1.0, 3.0, 7.0], &[3], Device::Cpu)?;
        let g1_cpu = Tensor::from_f32(&[1.0, 2.0, 3.0], &[3], Device::Cpu)?;
        let g2_cpu = Tensor::from_f32(&[4.0, 5.0], &[2], Device::Cpu)?;

        let x1_gpu = x1_cpu.to_device(dev)?.with_requires_grad(true);
        let x2_gpu = x2_cpu.to_device(dev)?.with_requires_grad(true);
        let a_gpu = a_cpu.to_device(dev)?.with_requires_grad(true);
        let b_gpu = b_cpu.to_device(dev)?.with_requires_grad(true);
        let seq_gpu = seq_cpu.to_device(dev)?;
        let vals_gpu = vals_cpu.to_device(dev)?;
        let hist_in_gpu = hist_in_cpu.to_device(dev)?;
        let test_set_gpu = test_set_cpu.to_device(dev)?;
        let g1_gpu = g1_cpu.to_device(dev)?.with_requires_grad(true);
        let g2_gpu = g2_cpu.to_device(dev)?.with_requires_grad(true);

        let fb_before = fire_backend::execution_stats().cpu_fallback_ops;

        // 1. cdist forward + backward + create_graph = true (p = 2.0 and p = 1.5)
        let d_gpu = cdist(&x1_gpu, &x2_gpu, 2.0)?;
        d_gpu.sum_dims(&[], false)?.backward()?;
        let cdist_g1_gpu = grad_ext(
            &[cdist(&x1_gpu, &x2_gpu, 1.5)?.sum_dims(&[], false)?],
            std::slice::from_ref(&x1_gpu),
            None,
            false,
            true,
            false,
        )?[0]
            .clone()
            .expect("igpu cdist g1");
        let _cdist_g2_gpu = grad_ext(
            &[cdist_g1_gpu.sum_dims(&[], false)?],
            std::slice::from_ref(&x1_gpu),
            None,
            false,
            false,
            false,
        )?;

        // 2. tensordot forward + backward
        let td_gpu = tensordot(&a_gpu, &b_gpu, TensordotDims::Count(1))?;
        td_gpu.sum_dims(&[], false)?.backward()?;

        // 3. searchsorted & bucketize
        let ss_gpu = searchsorted(&seq_gpu, &vals_gpu, false, false)?;
        let bk_gpu = bucketize(&vals_gpu, &seq_gpu, true, true)?;

        // 4. histc & histogram
        let hc_gpu = histc(&hist_in_gpu, 4, 0.0, 4.0)?;
        let (hg_gpu, he_gpu) = histogram(
            &hist_in_gpu,
            HistogramBins::Count(4),
            Some((0.0, 4.0)),
            None,
            false,
        )?;

        // 5. isin
        let isin_gpu = isin(&vals_gpu, &test_set_gpu, false, false)?;

        // 6. meshgrid & cartesian_prod
        let mg_gpu = meshgrid(&[&g1_gpu, &g2_gpu], MeshgridIndexing::Xy)?;
        let cp_gpu = cartesian_prod(&[&g1_gpu, &g2_gpu])?;

        // 7. block_diag forward + backward
        let bd_gpu = block_diag(&[&g1_gpu, &a_gpu])?;
        bd_gpu.sum_dims(&[], false)?.backward()?;

        // 8. vander forward + backward
        let vd_gpu = vander(&g1_gpu, Some(4), false)?;
        vd_gpu.sum_dims(&[], false)?.backward()?;

        let fb_after = fire_backend::execution_stats().cpu_fallback_ops;
        assert_eq!(
            fb_after - fb_before,
            0,
            "expected zero OpenCL iGPU CPU fallbacks across all Group 20 search/grid/distance ops"
        );

        // Verify numerical parity against CPU.
        assert_close_f32(
            "igpu.cdist",
            &d_gpu.to_f32_vec()?,
            &cdist(&x1_cpu, &x2_cpu, 2.0)?.to_f32_vec()?,
            1e-4,
        );
        assert_close_f32(
            "igpu.tensordot",
            &td_gpu.to_f32_vec()?,
            &tensordot(&a_cpu, &b_cpu, TensordotDims::Count(1))?.to_f32_vec()?,
            1e-4,
        );
        assert_eq!(
            ss_gpu.to_i64_vec()?,
            searchsorted(&seq_cpu, &vals_cpu, false, false)?.to_i64_vec()?
        );
        assert_eq!(
            bk_gpu.to_i32_vec()?,
            bucketize(&vals_cpu, &seq_cpu, true, true)?.to_i32_vec()?
        );
        assert_close_f32(
            "igpu.histc",
            &hc_gpu.to_f32_vec()?,
            &histc(&hist_in_cpu, 4, 0.0, 4.0)?.to_f32_vec()?,
            1e-5,
        );
        assert_close_f32(
            "igpu.histogram",
            &hg_gpu.to_f32_vec()?,
            &histogram(
                &hist_in_cpu,
                HistogramBins::Count(4),
                Some((0.0, 4.0)),
                None,
                false,
            )?
            .0
            .to_f32_vec()?,
            1e-5,
        );
        assert_eq!(he_gpu.dims(), &[5]);
        assert_eq!(
            isin_gpu.to_bool_vec()?,
            isin(&vals_cpu, &test_set_cpu, false, false)?.to_bool_vec()?
        );
        assert_eq!(mg_gpu[0].dims(), &[2, 3]);
        assert_close_f32(
            "igpu.cartesian_prod",
            &cp_gpu.to_f32_vec()?,
            &cartesian_prod(&[&g1_cpu, &g2_cpu])?.to_f32_vec()?,
            1e-6,
        );
        assert_close_f32(
            "igpu.block_diag",
            &bd_gpu.to_f32_vec()?,
            &block_diag(&[&g1_cpu, &a_cpu])?.to_f32_vec()?,
            1e-6,
        );
        assert_close_f32(
            "igpu.vander",
            &vd_gpu.to_f32_vec()?,
            &vander(&g1_cpu, Some(4), false)?.to_f32_vec()?,
            1e-5,
        );
        Ok(())
    }
}
