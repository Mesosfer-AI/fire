//! Differentiable scans (`cumsum`, `cumprod`), transforms (`roll`, `flip`, `repeat`, `tile`),
//! view transforms (`unbind`, `movedim`, `swapaxes`, `diag`, zero-copy `diagonal`, `trace`),
//! general differentiable `einsum`, and set/encoding ops (`one_hot`, `nonzero`, `unique`, `bincount`).

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use fire_types::{DType, Device, FireError, FireResult, Shape, Strides};

use crate::autograd::{is_grad_enabled, no_grad, GradNode, SavedSlot, SavedTensor};
use crate::ops::compare::decode_bytes_to_i64;
use crate::ops::{validate_float_dtype, validate_same_device};
use crate::tensor::factories::{encode_scalar, encode_scalar_i64};
use crate::tensor::{checked_byte_len, Tensor};

// ---------------------------------------------------------------------------
// Backward nodes
// ---------------------------------------------------------------------------

struct CumsumBackward {
    input: SavedSlot<Tensor>,
    dim: usize,
}

impl GradNode for CumsumBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        if is_grad_enabled() {
            let d = self.dim as isize;
            let gx = grad_output.flip(&[d])?.cumsum(d)?.flip(&[d])?;
            return Ok(vec![Some(gx)]);
        }
        let buf = grad_output.with_view(|vg| fire_backend::run_cumsum_backward(vg, self.dim))?;
        Ok(vec![Some(Tensor::from_storage_buffer(
            buf,
            grad_output.shape().clone(),
            grad_output.dtype(),
        ))])
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

struct CumprodBackward {
    state: SavedSlot<(Tensor, SavedTensor, SavedTensor)>,
    dim: usize,
}

impl GradNode for CumprodBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(inp, _, _)| vec![inp.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (_, saved_x, saved_y) = self.state.get()?;
        let x = saved_x.check_and_get()?;
        let y = saved_y.check_and_get()?;
        if is_grad_enabled() {
            if x.device() == Device::Meta || x.numel() == 0 {
                return Ok(vec![Some(Tensor::zeros(x.dims(), x.dtype(), x.device())?)]);
            }
            let d = self.dim as isize;
            let y_graph = x.cumprod(d)?;
            let has_zero = no_grad(|| -> FireResult<bool> {
                let zero_cnt = x
                    .eq_scalar(0.0)?
                    .to_dtype(DType::F32)?
                    .sum_dims(&[], false)?;
                Ok(zero_cnt.item_f32()? > 0.0)
            })?;
            if !has_zero {
                let rev_sum = grad_output
                    .mul(&y_graph)?
                    .flip(&[d])?
                    .cumsum(d)?
                    .flip(&[d])?;
                return Ok(vec![Some(rev_sum.div(x)?)]);
            }
            let n = x.dims()[self.dim];
            let mut one_dims = x.dims().to_vec();
            one_dims[self.dim] = 1;
            let ones_slice = Tensor::ones(&one_dims, x.dtype(), x.device())?;
            let mut grad_slices = Vec::with_capacity(n);
            for i in 0..n {
                let g_tail = grad_output.narrow(d, i, n - i)?;
                let suffix = if i + 1 < n {
                    let tail_prod = x.narrow(d, i + 1, n - 1 - i)?.cumprod(d)?;
                    Tensor::cat(&[&ones_slice, &tail_prod], d)?
                } else {
                    ones_slice.clone()
                };
                let weighted = g_tail.mul(&suffix)?.sum_dim(d, true)?;
                let slice_grad = if i == 0 {
                    weighted
                } else {
                    let prefix = y_graph.narrow(d, i - 1, 1)?;
                    weighted.mul(&prefix)?
                };
                grad_slices.push(slice_grad);
            }
            let refs: Vec<&Tensor> = grad_slices.iter().collect();
            return Ok(vec![Some(Tensor::cat(&refs, d)?)]);
        }
        let buf = Tensor::with_three_views(grad_output, x, y, |vg, vx, vy| {
            fire_backend::run_cumprod_backward(vg, vx, vy, self.dim)
        })?;
        Ok(vec![Some(Tensor::from_storage_buffer(
            buf,
            x.shape().clone(),
            x.dtype(),
        ))])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct RollBackward {
    input: SavedSlot<Tensor>,
    shifts: Vec<isize>,
    dims: Option<Vec<isize>>,
}

impl GradNode for RollBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let neg_shifts: Vec<isize> = match &self.dims {
            None => {
                let n = grad_output.numel() as i128;
                self.shifts
                    .iter()
                    .map(|&s| {
                        if n == 0 {
                            0
                        } else {
                            (-(s as i128)).rem_euclid(n) as isize
                        }
                    })
                    .collect()
            }
            Some(ds) => {
                let mut out = Vec::with_capacity(self.shifts.len());
                for (&s, &d) in self.shifts.iter().zip(ds.iter()) {
                    let dim_size = match grad_output.shape().resolve_dim_or_scalar(d)? {
                        Some(u) => grad_output.dims()[u],
                        None => 1,
                    };
                    let neg = if dim_size == 0 {
                        0
                    } else {
                        (-(s as i128)).rem_euclid(dim_size as i128) as isize
                    };
                    out.push(neg);
                }
                out
            }
        };
        let gx = grad_output.roll(&neg_shifts, self.dims.as_deref())?;
        Ok(vec![Some(gx)])
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

struct FlipBackward {
    input: SavedSlot<Tensor>,
    dims: Vec<isize>,
}

impl GradNode for FlipBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        Ok(vec![Some(grad_output.flip(&self.dims)?)])
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

struct RepeatBackward {
    input: SavedSlot<Tensor>,
    input_shape: Shape,
    repeats: Vec<usize>,
}

impl GradNode for RepeatBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        if self.input_shape.numel() == 0 || grad_output.numel() == 0 {
            let z = Tensor::zeros(
                self.input_shape.dims(),
                grad_output.dtype(),
                grad_output.device(),
            )?;
            return Ok(vec![Some(z)]);
        }
        let in_rank = self.input_shape.rank();
        let out_rank = self.repeats.len();
        let pad = out_rank - in_rank;
        let in_dims = self.input_shape.dims();

        let mut interleaved_dims = Vec::with_capacity(out_rank + in_rank);
        let mut sum_axes = Vec::with_capacity(out_rank);
        for (d, &r) in self.repeats.iter().enumerate() {
            if d < pad {
                sum_axes.push(interleaved_dims.len() as isize);
                interleaved_dims.push(r);
            } else {
                let s = in_dims[d - pad];
                if r > 1 {
                    sum_axes.push(interleaved_dims.len() as isize);
                    interleaved_dims.push(r);
                    interleaved_dims.push(s);
                } else {
                    interleaved_dims.push(s);
                }
            }
        }
        if sum_axes.is_empty() {
            return Ok(vec![Some(grad_output.clone())]);
        }
        let gx = grad_output
            .reshape(&interleaved_dims)?
            .sum_dims(&sum_axes, false)?;
        Ok(vec![Some(gx)])
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

struct DiagonalBackward {
    input: SavedSlot<Tensor>,
    input_shape: Shape,
    offset: isize,
    dim1: usize,
    dim2: usize,
}

impl GradNode for DiagonalBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let gx = diagonal_scatter(
            grad_output,
            &self.input_shape,
            self.offset,
            self.dim1,
            self.dim2,
        )?;
        Ok(vec![Some(gx)])
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

struct DiagonalScatterBackward {
    input: SavedSlot<Tensor>,
    offset: isize,
    dim1: usize,
    dim2: usize,
}

impl GradNode for DiagonalScatterBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let gx = grad_output
            .diagonal(self.offset, self.dim1 as isize, self.dim2 as isize)?
            .contiguous()?;
        Ok(vec![Some(gx)])
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

/// Scatters `src` onto the `(dim1, dim2)` diagonal at `offset` inside a zero-initialized tensor
/// of `target_shape`. Runs natively on CPU and iGPU (zero host fallback via strided `copy_`),
/// and attaches `DiagonalScatterBackward` when autograd is enabled for higher-order differentiation.
fn diagonal_scatter(
    src: &Tensor,
    target_shape: &Shape,
    offset: isize,
    dim1: usize,
    dim2: usize,
) -> FireResult<Tensor> {
    let raw_out = no_grad(|| -> FireResult<Tensor> {
        let out = Tensor::zeros(target_shape.dims(), src.dtype(), src.device())?;
        if src.numel() > 0 {
            let diag_view = out.diagonal(offset, dim1 as isize, dim2 as isize)?;
            diag_view.copy_(src)?;
        }
        Ok(out)
    })?;

    if is_grad_enabled() && src.requires_grad() && src.dtype().is_floating_point() {
        let node = DiagonalScatterBackward {
            input: SavedSlot::new(src.clone()),
            offset,
            dim1,
            dim2,
        };
        Ok(raw_out.attach_grad_fn(Arc::new(node)))
    } else {
        Ok(raw_out)
    }
}

// ---------------------------------------------------------------------------
// General differentiable Einstein summation (`einsum`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum AxisLabel {
    Ellipsis(usize),
    Char(u8),
}

struct SubscriptSpec {
    left: Vec<u8>,
    has_ellipsis: bool,
    right: Vec<u8>,
}

fn parse_subscript(raw: &str) -> FireResult<SubscriptSpec> {
    let bytes = raw.as_bytes();
    let mut left = Vec::new();
    let mut right = Vec::new();
    let mut has_ellipsis = false;
    let mut i = 0usize;

    while i < bytes.len() {
        let b = bytes[i];
        if b == b'.' {
            if i + 2 >= bytes.len() || bytes[i + 1] != b'.' || bytes[i + 2] != b'.' {
                return Err(FireError::InvalidArgument(format!(
                    "einsum(): malformed ellipsis in subscript '{raw}'"
                )));
            }
            if has_ellipsis {
                return Err(FireError::InvalidArgument(format!(
                    "einsum(): multiple ellipses in subscript '{raw}'"
                )));
            }
            has_ellipsis = true;
            i += 3;
        } else if b.is_ascii_alphabetic() {
            if has_ellipsis {
                right.push(b);
            } else {
                left.push(b);
            }
            i += 1;
        } else {
            return Err(FireError::InvalidArgument(format!(
                "einsum(): invalid subscript character '{}' in '{raw}'",
                b as char
            )));
        }
    }

    Ok(SubscriptSpec {
        left,
        has_ellipsis,
        right,
    })
}

fn permute_if_needed(t: Tensor, labels: &[AxisLabel], target: &[AxisLabel]) -> FireResult<Tensor> {
    debug_assert_eq!(labels.len(), target.len());
    let mut perm = Vec::with_capacity(target.len());
    let mut is_identity = true;
    for (out_idx, lbl) in target.iter().enumerate() {
        let src_idx = labels.iter().position(|x| x == lbl).ok_or_else(|| {
            FireError::InvalidArgument("einsum(): internal label lookup mismatch".into())
        })?;
        if src_idx != out_idx {
            is_identity = false;
        }
        perm.push(src_idx);
    }
    if is_identity {
        Ok(t)
    } else {
        t.permute(&perm)
    }
}

fn contract_pair(
    a: Tensor,
    la: Vec<AxisLabel>,
    b: Tensor,
    lb: Vec<AxisLabel>,
    needed_later: &HashSet<AxisLabel>,
    label_sizes: &HashMap<AxisLabel, usize>,
) -> FireResult<(Tensor, Vec<AxisLabel>)> {
    let lb_set: HashSet<AxisLabel> = lb.iter().copied().collect();
    let la_set: HashSet<AxisLabel> = la.iter().copied().collect();

    let mut batch = Vec::new();
    let mut contracted = Vec::new();
    let mut left_only = Vec::new();
    let mut right_only = Vec::new();

    for &lbl in &la {
        if lb_set.contains(&lbl) {
            if needed_later.contains(&lbl) {
                batch.push(lbl);
            } else {
                contracted.push(lbl);
            }
        } else {
            left_only.push(lbl);
        }
    }
    for &lbl in &lb {
        if !la_set.contains(&lbl) {
            right_only.push(lbl);
        }
    }

    let mut out_labels = Vec::with_capacity(batch.len() + left_only.len() + right_only.len());
    out_labels.extend_from_slice(&batch);
    out_labels.extend_from_slice(&left_only);
    out_labels.extend_from_slice(&right_only);

    let size_of = |lbl: AxisLabel| -> usize { *label_sizes.get(&lbl).unwrap_or(&1) };
    let out_dims: Vec<usize> = out_labels.iter().map(|&l| size_of(l)).collect();

    if contracted.is_empty() {
        // Pure outer / Hadamard / broadcasted multiplication along shared `batch` axes.
        let mut a_target = Vec::with_capacity(batch.len() + left_only.len());
        a_target.extend_from_slice(&batch);
        a_target.extend_from_slice(&left_only);
        let mut a_cur = permute_if_needed(a, &la, &a_target)?;
        for _ in 0..right_only.len() {
            a_cur = a_cur.unsqueeze(-1)?;
        }

        let mut b_target = Vec::with_capacity(batch.len() + right_only.len());
        b_target.extend_from_slice(&batch);
        b_target.extend_from_slice(&right_only);
        let mut b_cur = permute_if_needed(b, &lb, &b_target)?;
        let insert_pos = batch.len() as isize;
        for _ in 0..left_only.len() {
            b_cur = b_cur.unsqueeze(insert_pos)?;
        }

        let res = a_cur.mul(&b_cur)?;
        return Ok((res, out_labels));
    }

    // Matrix multiplication / dot contraction over `contracted` axes.
    let mut a_target = Vec::with_capacity(batch.len() + left_only.len() + contracted.len());
    a_target.extend_from_slice(&batch);
    a_target.extend_from_slice(&left_only);
    a_target.extend_from_slice(&contracted);
    let a_perm = permute_if_needed(a, &la, &a_target)?;

    let mut b_target = Vec::with_capacity(batch.len() + contracted.len() + right_only.len());
    b_target.extend_from_slice(&batch);
    b_target.extend_from_slice(&contracted);
    b_target.extend_from_slice(&right_only);
    let b_perm = permute_if_needed(b, &lb, &b_target)?;

    let b_dims: Vec<usize> = batch.iter().map(|&l| size_of(l)).collect();
    let checked_prod = |lbls: &[AxisLabel]| -> FireResult<usize> {
        lbls.iter().map(|&l| size_of(l)).try_fold(1usize, |acc, v| {
            acc.checked_mul(v).ok_or_else(|| {
                FireError::InvalidArgument("einsum dimension product overflow".into())
            })
        })
    };
    let m = checked_prod(&left_only)?;
    let k = checked_prod(&contracted)?;
    let n = checked_prod(&right_only)?;

    let res = if batch.is_empty() && left_only.is_empty() && right_only.is_empty() {
        let a_vec = a_perm.reshape(&[k])?;
        let b_vec = b_perm.reshape(&[k])?;
        a_vec.matmul(&b_vec)?
    } else {
        let mut a_mat_dims = b_dims.clone();
        a_mat_dims.push(m);
        a_mat_dims.push(k);

        let mut b_mat_dims = b_dims;
        b_mat_dims.push(k);
        b_mat_dims.push(n);

        let a_mat = a_perm.reshape(&a_mat_dims)?;
        let b_mat = b_perm.reshape(&b_mat_dims)?;
        let prod = a_mat.matmul(&b_mat)?;
        if prod.dims() == out_dims.as_slice() {
            prod
        } else {
            prod.reshape(&out_dims)?
        }
    };

    Ok((res, out_labels))
}

/// Planned pairwise contraction schedule and cost statistics returned by [`einsum_path`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EinsumPath {
    /// Ordered `(i, j)` (`i < j`) pairwise contraction indices applied to the active operand list
    /// (removing `j`, then `i`, and pushing the contracted result to the end of the active list).
    pub pairs: Vec<(usize, usize)>,
    /// FLOPs required by a naive simultaneous multi-operand contraction loop.
    pub naive_flops: u128,
    /// Total FLOPs of the greedy optimized contraction schedule.
    pub optimized_flops: u128,
    /// Element count of the largest intermediate (or final) tensor produced along the schedule.
    pub largest_intermediate: usize,
}

struct ParsedEinsum {
    device: Device,
    common_dtype: DType,
    lhs_specs: Vec<SubscriptSpec>,
    ell_ranks: Vec<usize>,
    ell_ndim: usize,
    label_sizes: HashMap<AxisLabel, usize>,
    op_labels_list: Vec<Vec<AxisLabel>>,
    output_labels: Vec<AxisLabel>,
    output_set: HashSet<AxisLabel>,
}

fn parse_einsum(equation: &str, operands: &[&Tensor]) -> FireResult<ParsedEinsum> {
    if operands.is_empty() {
        return Err(FireError::InvalidArgument(
            "einsum(): must specify at least one operand".into(),
        ));
    }

    let first = operands[0];
    let device = first.device();
    validate_float_dtype("einsum", first)?;
    let mut common_dtype = first.dtype();
    for &op in &operands[1..] {
        validate_same_device("einsum", first, op)?;
        validate_float_dtype("einsum", op)?;
        common_dtype = DType::promote(common_dtype, op.dtype());
    }

    let cleaned: String = equation
        .chars()
        .filter(|c| !c.is_ascii_whitespace())
        .collect();
    let mut arrow_parts = cleaned.split("->");
    let lhs_str = arrow_parts.next().unwrap_or("");
    let rhs_opt = arrow_parts.next();
    if arrow_parts.next().is_some() {
        return Err(FireError::InvalidArgument(format!(
            "einsum(): equation '{equation}' contains more than one '->'"
        )));
    }

    let lhs_terms: Vec<&str> = lhs_str.split(',').collect();
    if lhs_terms.len() != operands.len() {
        return Err(FireError::InvalidArgument(format!(
            "einsum(): equation has {} operand subscripts, but {} operands were provided",
            lhs_terms.len(),
            operands.len()
        )));
    }

    let mut lhs_specs = Vec::with_capacity(lhs_terms.len());
    for term in lhs_terms {
        lhs_specs.push(parse_subscript(term)?);
    }
    let rhs_spec = match rhs_opt {
        Some(rhs) => Some(parse_subscript(rhs)?),
        None => None,
    };

    // Resolve ellipsis broadcast shape across all operands.
    let mut ell_shape = Shape::scalar();
    let mut any_ellipsis = false;
    let mut ell_ranks = Vec::with_capacity(operands.len());
    for (idx, (&op, spec)) in operands.iter().zip(&lhs_specs).enumerate() {
        let named_len = spec.left.len() + spec.right.len();
        if spec.has_ellipsis {
            any_ellipsis = true;
            if op.rank() < named_len {
                return Err(FireError::ShapeMismatch(format!(
                    "einsum(): operand {idx} has rank {}, fewer than {} named subscripts",
                    op.rank(),
                    named_len
                )));
            }
            let erank = op.rank() - named_len;
            let op_ell = Shape::new(&op.dims()[spec.left.len()..spec.left.len() + erank]);
            ell_shape = Shape::broadcast(&ell_shape, &op_ell)?;
            ell_ranks.push(erank);
        } else {
            if op.rank() != named_len {
                return Err(FireError::ShapeMismatch(format!(
                    "einsum(): operand {idx} has rank {}, expected {named_len}",
                    op.rank()
                )));
            }
            ell_ranks.push(0);
        }
    }
    let ell_ndim = ell_shape.rank();

    // Build per-operand label vectors and unify dimension sizes across operands.
    let mut label_sizes: HashMap<AxisLabel, usize> = HashMap::new();
    let mut char_counts: HashMap<u8, usize> = HashMap::new();
    for (k, &sz) in ell_shape.dims().iter().enumerate() {
        label_sizes.insert(AxisLabel::Ellipsis(k), sz);
    }

    let mut op_labels_list: Vec<Vec<AxisLabel>> = Vec::with_capacity(operands.len());
    for (idx, (&op, spec)) in operands.iter().zip(&lhs_specs).enumerate() {
        let dims = op.dims();
        let erank = ell_ranks[idx];
        let ell_pad = ell_ndim.saturating_sub(erank);
        let cap =
            spec.left.len() + (if spec.has_ellipsis { ell_ndim } else { 0 }) + spec.right.len();
        let mut labels = Vec::with_capacity(cap);
        let mut raw_sizes = Vec::with_capacity(cap);

        for (i, &c) in spec.left.iter().enumerate() {
            let lbl = AxisLabel::Char(c);
            let sz = dims[i];
            match label_sizes.get(&lbl).copied() {
                None => {
                    label_sizes.insert(lbl, sz);
                }
                Some(prev) if prev == sz => {}
                Some(1) => {
                    label_sizes.insert(lbl, sz);
                }
                Some(_) if sz == 1 => {}
                Some(prev) => {
                    return Err(FireError::ShapeMismatch(format!(
                        "einsum(): size mismatch for label '{}' ({prev} vs {sz})",
                        c as char
                    )));
                }
            }
            *char_counts.entry(c).or_insert(0) += 1;
            labels.push(lbl);
            raw_sizes.push(sz);
        }

        if spec.has_ellipsis {
            for k in 0..ell_ndim {
                let sz = if k < ell_pad {
                    1
                } else {
                    dims[spec.left.len() + (k - ell_pad)]
                };
                let lbl = AxisLabel::Ellipsis(k);
                let target = ell_shape.dims()[k];
                if sz != target && sz != 1 {
                    return Err(FireError::ShapeMismatch(format!(
                        "einsum(): ellipsis dimension mismatch at axis {k} ({sz} vs {target})"
                    )));
                }
                labels.push(lbl);
                raw_sizes.push(sz);
            }
        }

        let right_start = spec.left.len() + erank;
        for (i, &c) in spec.right.iter().enumerate() {
            let lbl = AxisLabel::Char(c);
            let sz = dims[right_start + i];
            match label_sizes.get(&lbl).copied() {
                None => {
                    label_sizes.insert(lbl, sz);
                }
                Some(prev) if prev == sz => {}
                Some(1) => {
                    label_sizes.insert(lbl, sz);
                }
                Some(_) if sz == 1 => {}
                Some(prev) => {
                    return Err(FireError::ShapeMismatch(format!(
                        "einsum(): size mismatch for label '{}' ({prev} vs {sz})",
                        c as char
                    )));
                }
            }
            *char_counts.entry(c).or_insert(0) += 1;
            labels.push(lbl);
            raw_sizes.push(sz);
        }

        // PyTorch requires repeated labels within the same operand to have identical sizes.
        for p1 in 0..labels.len() {
            for p2 in (p1 + 1)..labels.len() {
                if labels[p1] == labels[p2] && raw_sizes[p1] != raw_sizes[p2] {
                    return Err(FireError::ShapeMismatch(format!(
                        "einsum(): repeated subscript in operand {idx} has mismatched sizes ({} vs {})",
                        raw_sizes[p1], raw_sizes[p2]
                    )));
                }
            }
        }

        op_labels_list.push(labels);
    }

    // Build output label ordering (explicit or implicit alphabetical).
    let output_labels: Vec<AxisLabel> = if let Some(ref rhs) = rhs_spec {
        let mut out = Vec::with_capacity(
            rhs.left.len() + (if rhs.has_ellipsis { ell_ndim } else { 0 }) + rhs.right.len(),
        );
        let mut seen = HashSet::new();
        let mut push_checked = |lbl: AxisLabel| -> FireResult<()> {
            if !seen.insert(lbl) {
                return Err(FireError::InvalidArgument(format!(
                    "einsum(): duplicate output label in '{equation}'"
                )));
            }
            if !label_sizes.contains_key(&lbl) {
                return Err(FireError::InvalidArgument(format!(
                    "einsum(): output label not present in any input in '{equation}'"
                )));
            }
            out.push(lbl);
            Ok(())
        };

        for &c in &rhs.left {
            push_checked(AxisLabel::Char(c))?;
        }
        if rhs.has_ellipsis {
            for k in 0..ell_ndim {
                push_checked(AxisLabel::Ellipsis(k))?;
            }
        }
        for &c in &rhs.right {
            push_checked(AxisLabel::Char(c))?;
        }
        out
    } else {
        let mut out = Vec::new();
        if any_ellipsis {
            for k in 0..ell_ndim {
                out.push(AxisLabel::Ellipsis(k));
            }
        }
        let mut singletons: Vec<u8> = char_counts
            .iter()
            .filter_map(|(&c, &cnt)| (cnt == 1).then_some(c))
            .collect();
        singletons.sort_unstable();
        for c in singletons {
            out.push(AxisLabel::Char(c));
        }
        out
    };

    let output_set: HashSet<AxisLabel> = output_labels.iter().copied().collect();

    Ok(ParsedEinsum {
        device,
        common_dtype,
        lhs_specs,
        ell_ranks,
        ell_ndim,
        label_sizes,
        op_labels_list,
        output_labels,
        output_set,
    })
}

fn labels_product(labels: &[AxisLabel], label_sizes: &HashMap<AxisLabel, usize>) -> u128 {
    labels
        .iter()
        .map(|l| *label_sizes.get(l).unwrap_or(&1) as u128)
        .fold(1u128, u128::saturating_mul)
}

fn deduplicate_operand_labels(mut labels: Vec<AxisLabel>) -> Vec<AxisLabel> {
    loop {
        let mut dup_pair: Option<(usize, usize)> = None;
        'outer: for p1 in 0..labels.len() {
            for p2 in (p1 + 1)..labels.len() {
                if labels[p1] == labels[p2] {
                    dup_pair = Some((p1, p2));
                    break 'outer;
                }
            }
        }
        let Some((p1, p2)) = dup_pair else {
            break;
        };
        let lbl = labels[p1];
        labels.remove(p2);
        labels.remove(p1);
        labels.push(lbl);
    }
    labels
}

/// Plans a greedy FLOP- and memory-minimizing pairwise contraction path (matching `opt_einsum`
/// greedy heuristic: prefer pairs sharing contracted indices, then minimize `(mem_delta, flops)`).
fn plan_contraction_path(parsed: &ParsedEinsum) -> EinsumPath {
    let label_sizes = &parsed.label_sizes;
    let output_set = &parsed.output_set;

    // Naive simultaneous contraction cost over the union of all input indices.
    let mut all_labels: HashSet<AxisLabel> = HashSet::new();
    for labels in &parsed.op_labels_list {
        all_labels.extend(labels.iter().copied());
    }
    let all_prod: u128 = all_labels
        .iter()
        .map(|l| *label_sizes.get(l).unwrap_or(&1) as u128)
        .fold(1u128, u128::saturating_mul);
    let has_contraction = all_labels.iter().any(|l| !output_set.contains(l));
    let num_operands = parsed.op_labels_list.len();
    let naive_flops = if num_operands <= 1 {
        if has_contraction {
            all_prod
        } else {
            0
        }
    } else {
        let op_factor = (num_operands as u128 - 1) + u128::from(has_contraction);
        all_prod.saturating_mul(op_factor)
    };

    // Apply per-operand diagonal deduplication and unique dead-label reductions to mirror Step 1.
    let mut active_labels: Vec<Vec<AxisLabel>> = parsed
        .op_labels_list
        .iter()
        .cloned()
        .map(deduplicate_operand_labels)
        .collect();

    let mut total_occurrences: HashMap<AxisLabel, usize> = HashMap::new();
    for labels in &active_labels {
        for &lbl in labels {
            *total_occurrences.entry(lbl).or_insert(0) += 1;
        }
    }

    let mut optimized_flops = 0u128;
    let mut largest_intermediate = 0usize;

    for labels in &mut active_labels {
        let has_dead = labels
            .iter()
            .any(|lbl| !output_set.contains(lbl) && total_occurrences.get(lbl).copied() == Some(1));
        if has_dead {
            let before_prod = labels_product(labels, label_sizes);
            optimized_flops = optimized_flops.saturating_add(before_prod);
            labels.retain(|lbl| {
                output_set.contains(lbl) || total_occurrences.get(lbl).copied() != Some(1)
            });
            let after_size =
                usize::try_from(labels_product(labels, label_sizes)).unwrap_or(usize::MAX);
            largest_intermediate = largest_intermediate.max(after_size);
        }
    }

    if active_labels.len() == 1 {
        let out_size =
            usize::try_from(labels_product(&active_labels[0], label_sizes)).unwrap_or(usize::MAX);
        largest_intermediate = largest_intermediate.max(out_size);
        return EinsumPath {
            pairs: Vec::new(),
            naive_flops,
            optimized_flops,
            largest_intermediate,
        };
    }

    let to_i128 = |v: u128| -> i128 { i128::try_from(v).unwrap_or(i128::MAX) };
    let mut pairs = Vec::with_capacity(active_labels.len().saturating_sub(1));

    while active_labels.len() > 1 {
        let mut best_pair = (0usize, 1usize);
        let mut best_key: Option<(u8, i128, u128)> = None;
        let mut best_step_flops = 0u128;
        let mut best_out_size = 0u128;
        let mut best_out_labels: Vec<AxisLabel> = Vec::new();

        for i in 0..active_labels.len() {
            for j in (i + 1)..active_labels.len() {
                let la = &active_labels[i];
                let lb = &active_labels[j];

                let mut needed: HashSet<AxisLabel> = output_set.clone();
                for (k, lk) in active_labels.iter().enumerate() {
                    if k != i && k != j {
                        needed.extend(lk.iter().copied());
                    }
                }

                let la_set: HashSet<AxisLabel> = la.iter().copied().collect();
                let lb_set: HashSet<AxisLabel> = lb.iter().copied().collect();

                let mut batch = Vec::new();
                let mut contracted = Vec::new();
                let mut left_only = Vec::new();
                let mut right_only = Vec::new();

                for &lbl in la {
                    if lb_set.contains(&lbl) {
                        if needed.contains(&lbl) {
                            batch.push(lbl);
                        } else {
                            contracted.push(lbl);
                        }
                    } else {
                        left_only.push(lbl);
                    }
                }
                for &lbl in lb {
                    if !la_set.contains(&lbl) {
                        right_only.push(lbl);
                    }
                }

                let mut out_labels =
                    Vec::with_capacity(batch.len() + left_only.len() + right_only.len());
                out_labels.extend_from_slice(&batch);
                out_labels.extend_from_slice(&left_only);
                out_labels.extend_from_slice(&right_only);

                let size_i = labels_product(la, label_sizes);
                let size_j = labels_product(lb, label_sizes);
                let out_size = labels_product(&out_labels, label_sizes);
                let contracted_prod = labels_product(&contracted, label_sizes);
                let all_pair_prod = out_size.saturating_mul(contracted_prod);
                let step_flops = if contracted.is_empty() {
                    all_pair_prod
                } else {
                    all_pair_prod.saturating_mul(2)
                };

                // Tier 0: contracts at least one shared index; Tier 1: shares batch/Hadamard
                // indices; Tier 2: pure outer product with no shared indices.
                let tier = if !contracted.is_empty() {
                    0u8
                } else if !batch.is_empty() {
                    1u8
                } else {
                    2u8
                };
                let mem_delta =
                    to_i128(out_size).saturating_sub(to_i128(size_i.saturating_add(size_j)));
                let key = (tier, mem_delta, step_flops);

                if best_key.is_none_or(|bk| key < bk) {
                    best_key = Some(key);
                    best_pair = (i, j);
                    best_step_flops = step_flops;
                    best_out_size = out_size;
                    best_out_labels = out_labels;
                }
            }
        }

        pairs.push(best_pair);
        optimized_flops = optimized_flops.saturating_add(best_step_flops);
        let out_size_usize = usize::try_from(best_out_size).unwrap_or(usize::MAX);
        largest_intermediate = largest_intermediate.max(out_size_usize);

        let (i, j) = best_pair;
        active_labels.remove(j);
        active_labels.remove(i);
        active_labels.push(best_out_labels);
    }

    EinsumPath {
        pairs,
        naive_flops,
        optimized_flops,
        largest_intermediate,
    }
}

/// Computes the greedy FLOP- and memory-minimizing pairwise contraction path for an Einstein
/// summation without executing tensor kernels, returning [`EinsumPath`] statistics.
pub fn einsum_path(equation: &str, operands: &[&Tensor]) -> FireResult<EinsumPath> {
    let parsed = parse_einsum(equation, operands)?;
    Ok(plan_contraction_path(&parsed))
}

/// Evaluates general differentiable Einstein summation matching `torch.einsum`.
///
/// Supports explicit (`->`) and implicit alphabetical output subscripts, ellipsis (`...`) with
/// NumPy/PyTorch batch broadcasting, repeated labels within an operand (trace / diagonal
/// extraction), and N-operand contraction via a greedy FLOP/memory-minimizing pairwise path
/// using differentiable `Tensor` operations (`diagonal`, `permute`, `reshape`, `sum_dims`,
/// `matmul`, `mul`), preserving full first- and higher-order autograd across CPU and iGPU.
pub fn einsum(equation: &str, operands: &[&Tensor]) -> FireResult<Tensor> {
    let parsed = parse_einsum(equation, operands)?;
    let path = plan_contraction_path(&parsed);
    let ParsedEinsum {
        device,
        common_dtype,
        lhs_specs,
        ell_ranks,
        ell_ndim,
        label_sizes,
        op_labels_list,
        output_labels,
        output_set,
    } = parsed;

    // Step 1: Promote dtypes, insert leading ellipsis dims, expand broadcast axes,
    // and extract diagonals for repeated labels within each operand.
    let mut active: Vec<(Tensor, Vec<AxisLabel>)> = Vec::with_capacity(operands.len());
    for (idx, ((&op, spec), mut labels)) in operands
        .iter()
        .zip(&lhs_specs)
        .zip(op_labels_list)
        .enumerate()
    {
        let mut t = if op.dtype() == common_dtype {
            op.clone()
        } else {
            op.to_dtype(common_dtype)?
        };

        if spec.has_ellipsis {
            let erank = ell_ranks[idx];
            let ell_pad = ell_ndim.saturating_sub(erank);
            let insert_at = spec.left.len() as isize;
            for _ in 0..ell_pad {
                t = t.unsqueeze(insert_at)?;
            }
        }

        // Expand any size-1 axis whose unified label size differs from 1 (zero-copy view).
        let mut target_dims = t.dims().to_vec();
        let mut needs_expand = false;
        for (ax, &lbl) in labels.iter().enumerate() {
            let target = *label_sizes.get(&lbl).unwrap_or(&target_dims[ax]);
            if target_dims[ax] == 1 && target != 1 {
                target_dims[ax] = target;
                needs_expand = true;
            }
        }
        if needs_expand {
            t = t.expand(&target_dims)?;
        }

        // Reduce repeated labels within this operand via zero-copy `diagonal(0, p1, p2)`.
        loop {
            let mut dup_pair: Option<(usize, usize)> = None;
            'outer: for p1 in 0..labels.len() {
                for p2 in (p1 + 1)..labels.len() {
                    if labels[p1] == labels[p2] {
                        dup_pair = Some((p1, p2));
                        break 'outer;
                    }
                }
            }
            let Some((p1, p2)) = dup_pair else {
                break;
            };
            let lbl = labels[p1];
            t = t.diagonal(0, p1 as isize, p2 as isize)?;
            labels.remove(p2);
            labels.remove(p1);
            labels.push(lbl);
        }

        active.push((t, labels));
    }

    // Sum out any labels appearing ONLY in a single operand and NOT in `output_set`.
    let mut total_occurrences: HashMap<AxisLabel, usize> = HashMap::new();
    for (_, labels) in &active {
        for &lbl in labels {
            *total_occurrences.entry(lbl).or_insert(0) += 1;
        }
    }
    for (t, labels) in &mut active {
        let mut sum_axes = Vec::new();
        let mut kept_labels = Vec::with_capacity(labels.len());
        for (ax, &lbl) in labels.iter().enumerate() {
            if !output_set.contains(&lbl) && total_occurrences.get(&lbl).copied() == Some(1) {
                sum_axes.push(ax as isize);
            } else {
                kept_labels.push(lbl);
            }
        }
        if !sum_axes.is_empty() {
            *t = t.sum_dims(&sum_axes, false)?;
            *labels = kept_labels;
        }
    }

    // Step 2: Execute the planned greedy FLOP/memory-minimizing pairwise contraction path.
    for (i, j) in path.pairs {
        if i >= j || j >= active.len() {
            return Err(FireError::InvalidArgument(
                "einsum(): internal contraction path index out of bounds".into(),
            ));
        }
        let (b, lb) = active.remove(j);
        let (a, la) = active.remove(i);

        let mut needed_later: HashSet<AxisLabel> = output_set.clone();
        for (_, lk) in &active {
            needed_later.extend(lk.iter().copied());
        }

        let (res, res_labels) = contract_pair(a, la, b, lb, &needed_later, &label_sizes)?;
        active.push((res, res_labels));
    }

    // Step 3: Permute final tensor to match `output_labels`.
    let (final_t, final_labels) = active.pop().ok_or_else(|| {
        FireError::InvalidArgument("einsum(): internal empty contraction state".into())
    })?;
    if final_labels.len() != output_labels.len() {
        return Err(FireError::ShapeMismatch(format!(
            "einsum(): final rank {} does not match output rank {}",
            final_labels.len(),
            output_labels.len()
        )));
    }
    let out = permute_if_needed(final_t, &final_labels, &output_labels)?;
    debug_assert_eq!(out.device(), device);
    Ok(out)
}

// ---------------------------------------------------------------------------
// Set-op helpers (`unique`)
// ---------------------------------------------------------------------------

#[inline]
fn canon_f64_key(v: f64) -> u64 {
    if v == 0.0 {
        0.0f64.to_bits()
    } else if v.is_nan() {
        f64::NAN.to_bits()
    } else {
        v.to_bits()
    }
}

#[inline]
fn cmp_f64_unique(a: f64, b: f64) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => {
            let ca = if a == 0.0 { 0.0 } else { a };
            let cb = if b == 0.0 { 0.0 } else { b };
            ca.total_cmp(&cb)
        }
    }
}

// ---------------------------------------------------------------------------
// Tensor methods
// ---------------------------------------------------------------------------

impl Tensor {
    /// Cumulative sum of elements along `dim`, matching `torch.cumsum`.
    pub fn cumsum(&self, dim: isize) -> FireResult<Self> {
        let Some(d) = self.shape().resolve_dim_or_scalar(dim)? else {
            return self.clone_tensor();
        };
        let out_buf = self.with_view(|vx| fire_backend::run_cumsum(vx, d))?;
        let grad_fn: Option<Arc<dyn GradNode>> =
            if is_grad_enabled() && self.requires_grad() && self.dtype().is_floating_point() {
                Some(Arc::new(CumsumBackward {
                    input: SavedSlot::new(self.clone()),
                    dim: d,
                }))
            } else {
                None
            };
        Ok(Self::from_buffer_with_grad(
            out_buf,
            self.shape().clone(),
            self.dtype(),
            grad_fn,
        ))
    }

    /// Cumulative product of elements along `dim`, matching `torch.cumprod` (with zero-safe backward).
    pub fn cumprod(&self, dim: isize) -> FireResult<Self> {
        let Some(d) = self.shape().resolve_dim_or_scalar(dim)? else {
            return self.clone_tensor();
        };
        let out_buf = self.with_view(|vx| fire_backend::run_cumprod(vx, d))?;
        let raw_out = Self::from_storage_buffer(out_buf, self.shape().clone(), self.dtype());
        if !is_grad_enabled() || !self.requires_grad() || !self.dtype().is_floating_point() {
            return Ok(raw_out);
        }
        let node = CumprodBackward {
            state: SavedSlot::new((
                self.clone(),
                SavedTensor::save(self)?,
                SavedTensor::save(&raw_out)?,
            )),
            dim: d,
        };
        Ok(raw_out.attach_grad_fn(Arc::new(node)))
    }

    /// Circularly shifts elements along `dims` (or flattened tensor when `dims` is `None`),
    /// matching `torch.roll`.
    pub fn roll(&self, shifts: &[isize], dims: Option<&[isize]>) -> FireResult<Self> {
        if shifts.is_empty() {
            return Err(FireError::InvalidArgument(
                "roll(): shifts cannot be empty".into(),
            ));
        }
        let resolved_dims: Option<Vec<usize>> = match dims {
            None => {
                if shifts.len() != 1 {
                    return Err(FireError::InvalidArgument(format!(
                        "roll(): dims must be specified when {} shifts are given",
                        shifts.len()
                    )));
                }
                None
            }
            Some(ds) => {
                if shifts.len() != ds.len() {
                    return Err(FireError::InvalidArgument(format!(
                        "roll(): shifts length ({}) must match dims length ({})",
                        shifts.len(),
                        ds.len()
                    )));
                }
                let mut r = Vec::with_capacity(ds.len());
                for &d in ds {
                    match self.shape().resolve_dim_or_scalar(d)? {
                        Some(u) => r.push(u),
                        None => r.push(0),
                    }
                }
                Some(r)
            }
        };

        let out_buf =
            self.with_view(|vx| fire_backend::run_roll(vx, shifts, resolved_dims.as_deref()))?;
        let grad_fn: Option<Arc<dyn GradNode>> =
            if is_grad_enabled() && self.requires_grad() && self.dtype().is_floating_point() {
                Some(Arc::new(RollBackward {
                    input: SavedSlot::new(self.clone()),
                    shifts: shifts.to_vec(),
                    dims: dims.map(|ds| ds.to_vec()),
                }))
            } else {
                None
            };
        Ok(Self::from_buffer_with_grad(
            out_buf,
            self.shape().clone(),
            self.dtype(),
            grad_fn,
        ))
    }

    /// Reverses the order of elements along each unique dimension in `dims`, matching `torch.flip`.
    ///
    /// Duplicate dimensions are rejected with `FireError::InvalidArgument`.
    pub fn flip(&self, dims: &[isize]) -> FireResult<Self> {
        let rank = self.rank();
        let mut seen = vec![false; rank];
        let mut resolved = Vec::with_capacity(dims.len());
        for &d in dims {
            let u = self.shape().resolve_dim(d)?;
            if seen[u] {
                return Err(FireError::InvalidArgument(format!(
                    "flip(): duplicate dimension {d} (resolved {u})"
                )));
            }
            seen[u] = true;
            resolved.push(u);
        }

        let out_buf = self.with_view(|vx| fire_backend::run_flip(vx, &resolved))?;
        let grad_fn: Option<Arc<dyn GradNode>> =
            if is_grad_enabled() && self.requires_grad() && self.dtype().is_floating_point() {
                Some(Arc::new(FlipBackward {
                    input: SavedSlot::new(self.clone()),
                    dims: resolved.into_iter().map(|u| u as isize).collect(),
                }))
            } else {
                None
            };
        Ok(Self::from_buffer_with_grad(
            out_buf,
            self.shape().clone(),
            self.dtype(),
            grad_fn,
        ))
    }

    /// Repeats this tensor along each dimension (`repeats.len() >= self.rank()`),
    /// matching `Tensor.repeat`.
    pub fn repeat(&self, repeats: &[usize]) -> FireResult<Self> {
        let in_rank = self.rank();
        let out_rank = repeats.len();
        if out_rank < in_rank {
            return Err(FireError::ShapeMismatch(format!(
                "repeat(): number of repeat dimensions ({out_rank}) cannot be smaller than tensor rank ({in_rank})"
            )));
        }
        let pad = out_rank - in_rank;
        let in_dims = self.dims();
        let mut out_dims = Vec::with_capacity(out_rank);
        for (d, &r) in repeats.iter().enumerate() {
            let sz = if d < pad {
                r
            } else {
                r.checked_mul(in_dims[d - pad]).ok_or_else(|| {
                    FireError::InvalidArgument(format!("repeat(): output dim {d} overflows usize"))
                })?
            };
            out_dims.push(sz);
        }
        let out_shape = Shape::try_new(&out_dims)?;
        let out_buf = self.with_view(|vx| fire_backend::run_repeat(vx, repeats))?;
        let grad_fn: Option<Arc<dyn GradNode>> =
            if is_grad_enabled() && self.requires_grad() && self.dtype().is_floating_point() {
                Some(Arc::new(RepeatBackward {
                    input: SavedSlot::new(self.clone()),
                    input_shape: self.shape().clone(),
                    repeats: repeats.to_vec(),
                }))
            } else {
                None
            };
        Ok(Self::from_buffer_with_grad(
            out_buf,
            out_shape,
            self.dtype(),
            grad_fn,
        ))
    }

    /// Tiles this tensor according to `reps`, matching `torch.tile` (prepending `1`s when
    /// `reps.len() < self.rank()`, or prepending singleton input dims when `reps.len() > self.rank()`).
    pub fn tile(&self, reps: &[usize]) -> FireResult<Self> {
        let rank = self.rank();
        if reps.len() < rank {
            let mut padded = vec![1usize; rank - reps.len()];
            padded.extend_from_slice(reps);
            self.repeat(&padded)
        } else {
            self.repeat(reps)
        }
    }

    /// Removes dimension `dim` and returns a vector of zero-copy `select` views along it,
    /// matching `torch.unbind`.
    pub fn unbind(&self, dim: isize) -> FireResult<Vec<Self>> {
        let d = self.shape().resolve_dim(dim)?;
        let size = self.dims()[d];
        let mut out = Vec::with_capacity(size);
        for i in 0..size {
            out.push(self.select(d as isize, i as isize)?);
        }
        Ok(out)
    }

    /// Moves dimensions at `source` to positions `destination` (zero-copy `permute` view),
    /// matching `torch.movedim`.
    pub fn movedim(&self, source: &[isize], destination: &[isize]) -> FireResult<Self> {
        if source.len() != destination.len() {
            return Err(FireError::InvalidArgument(format!(
                "movedim(): source length ({}) must match destination length ({})",
                source.len(),
                destination.len()
            )));
        }
        let rank = self.rank();
        let mut src_seen = vec![false; rank];
        let mut dst_seen = vec![false; rank];
        let mut dst_slots: Vec<Option<usize>> = vec![None; rank];

        for (&s_raw, &d_raw) in source.iter().zip(destination) {
            let s = self.shape().resolve_dim(s_raw)?;
            let d = self.shape().resolve_dim(d_raw)?;
            if src_seen[s] {
                return Err(FireError::InvalidArgument(format!(
                    "movedim(): duplicate source dimension {s_raw} (resolved {s})"
                )));
            }
            if dst_seen[d] {
                return Err(FireError::InvalidArgument(format!(
                    "movedim(): duplicate destination dimension {d_raw} (resolved {d})"
                )));
            }
            src_seen[s] = true;
            dst_seen[d] = true;
            dst_slots[d] = Some(s);
        }

        let mut remaining = (0..rank).filter(|&i| !src_seen[i]);
        let mut perm = Vec::with_capacity(rank);
        for slot in dst_slots {
            match slot {
                Some(s) => perm.push(s),
                None => {
                    let next = remaining.next().ok_or_else(|| {
                        FireError::InvalidArgument("movedim(): internal permutation error".into())
                    })?;
                    perm.push(next);
                }
            }
        }
        self.permute(&perm)
    }

    /// Swaps `axis0` and `axis1` via zero-copy `transpose`, matching `torch.swapaxes`.
    pub fn swapaxes(&self, axis0: isize, axis1: isize) -> FireResult<Self> {
        self.transpose(axis0, axis1)
    }

    /// Returns a true zero-copy strided view of the diagonal elements taken along `(dim1, dim2)`
    /// with `offset`, sharing exact backing `Storage` and matching `torch.diagonal` layout verbatim.
    pub fn diagonal(&self, offset: isize, dim1: isize, dim2: isize) -> FireResult<Self> {
        let rank = self.rank();
        if rank < 2 {
            return Err(FireError::ShapeMismatch(format!(
                "diagonal() requires a tensor with at least 2 dimensions, got shape {}",
                self.shape()
            )));
        }
        let d1 = self.shape().resolve_dim(dim1)?;
        let d2 = self.shape().resolve_dim(dim2)?;
        if d1 == d2 {
            return Err(FireError::InvalidArgument(format!(
                "diagonal(): dim1 ({dim1}) and dim2 ({dim2}) cannot be identical"
            )));
        }

        let dims = self.dims();
        let strides = self.strides().as_slice();
        let size1 = dims[d1];
        let size2 = dims[d2];
        let stride1 = strides[d1];
        let stride2 = strides[d2];

        let (diag_size, new_offset) = if offset >= 0 {
            let off = offset as usize;
            let len = size1.min(size2.saturating_sub(off));
            let next_off = if len == 0 {
                self.storage_offset()
            } else {
                let delta = off.checked_mul(stride2).ok_or_else(|| {
                    FireError::OutOfBounds("diagonal(): storage offset overflow".into())
                })?;
                self.storage_offset().checked_add(delta).ok_or_else(|| {
                    FireError::OutOfBounds("diagonal(): storage offset overflow".into())
                })?
            };
            (len, next_off)
        } else {
            let neg_off = offset.unsigned_abs();
            let len = size2.min(size1.saturating_sub(neg_off));
            let next_off = if len == 0 {
                self.storage_offset()
            } else {
                let delta = neg_off.checked_mul(stride1).ok_or_else(|| {
                    FireError::OutOfBounds("diagonal(): storage offset overflow".into())
                })?;
                self.storage_offset().checked_add(delta).ok_or_else(|| {
                    FireError::OutOfBounds("diagonal(): storage offset overflow".into())
                })?
            };
            (len, next_off)
        };

        let mut new_dims = Vec::with_capacity(rank - 1);
        let mut new_strides = Vec::with_capacity(rank - 1);
        for i in 0..rank {
            if i != d1 && i != d2 {
                new_dims.push(dims[i]);
                new_strides.push(strides[i]);
            }
        }
        let diag_stride = stride1
            .checked_add(stride2)
            .ok_or_else(|| FireError::OutOfBounds("diagonal(): diag stride overflow".into()))?;
        new_dims.push(diag_size);
        new_strides.push(diag_stride);

        let grad_fn: Option<Arc<dyn GradNode>> =
            if is_grad_enabled() && self.requires_grad() && self.dtype().is_floating_point() {
                Some(Arc::new(DiagonalBackward {
                    input: SavedSlot::new(self.clone()),
                    input_shape: self.shape().clone(),
                    offset,
                    dim1: d1,
                    dim2: d2,
                }))
            } else {
                None
            };

        Ok(self.make_view_tensor(
            Shape::from(new_dims),
            Strides::new(&new_strides),
            new_offset,
            grad_fn,
        ))
    }

    /// Constructs a 2D diagonal matrix from a 1D vector or extracts a 1D diagonal from a 2D matrix,
    /// matching `torch.diag`.
    pub fn diag(&self, diagonal: isize) -> FireResult<Self> {
        match self.rank() {
            1 => {
                let n = self.dims()[0];
                let m = n.checked_add(diagonal.unsigned_abs()).ok_or_else(|| {
                    FireError::InvalidArgument("diag(): matrix dimension overflow".into())
                })?;
                let target_shape = Shape::try_new(&[m, m])?;
                diagonal_scatter(self, &target_shape, diagonal, 0, 1)
            }
            2 => self.diagonal(diagonal, 0, 1)?.contiguous(),
            r => Err(FireError::ShapeMismatch(format!(
                "diag() expects a 1D or 2D tensor, got {r}D shape {}",
                self.shape()
            ))),
        }
    }

    /// Computes the sum of the main diagonal of a 2D matrix, matching `torch.trace`.
    pub fn trace(&self) -> FireResult<Self> {
        if self.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "trace() expects a 2D tensor, got {}D shape {}",
                self.rank(),
                self.shape()
            )));
        }
        if self.dtype().is_floating_point() {
            return self.diagonal(0, 0, 1)?.sum_dims(&[], false);
        }
        if self.device() == Device::Meta {
            return Tensor::zeros(&[], DType::I64, Device::Meta);
        }
        crate::record_host_fallback(self.device());
        let diag = self.diagonal(0, 0, 1)?;
        let vals = decode_bytes_to_i64(&diag.to_bytes()?, diag.dtype())?;
        let sum: i64 = vals.into_iter().fold(0i64, i64::wrapping_add);
        Tensor::from_i64(&[sum], &[], self.device())
    }

    /// Evaluates general differentiable Einstein summation matching `torch.einsum`.
    pub fn einsum(equation: &str, operands: &[&Tensor]) -> FireResult<Self> {
        einsum(equation, operands)
    }

    /// Computes the greedy FLOP- and memory-minimizing pairwise contraction path for [`Self::einsum`].
    pub fn einsum_path(equation: &str, operands: &[&Tensor]) -> FireResult<EinsumPath> {
        einsum_path(equation, operands)
    }

    /// Encodes integer `I32`/`I64` class indices into an `I64` one-hot tensor of shape
    /// `[...self.shape, num_classes]`, matching `torch.nn.functional.one_hot`.
    ///
    /// Pass `num_classes = -1` to infer `max(self) + 1`.
    pub fn one_hot(&self, num_classes: isize) -> FireResult<Self> {
        if !matches!(self.dtype(), DType::I32 | DType::I64) {
            return Err(FireError::DTypeMismatch(format!(
                "one_hot() requires I32 or I64 indices, got {}",
                self.dtype()
            )));
        }
        if num_classes != -1 && num_classes <= 0 {
            return Err(FireError::InvalidArgument(format!(
                "one_hot(): num_classes must be -1 or > 0, got {num_classes}"
            )));
        }

        let nc: usize = if num_classes == -1 {
            if self.device() == Device::Meta {
                return Err(FireError::InvalidArgument(
                    "one_hot(): num_classes=-1 is not supported on Meta device".into(),
                ));
            }
            if self.numel() == 0 {
                0
            } else {
                crate::record_host_fallback(self.device());
                let vals = match self.dtype() {
                    DType::I32 => self
                        .to_i32_vec()?
                        .into_iter()
                        .map(i64::from)
                        .collect::<Vec<_>>(),
                    DType::I64 => self.to_i64_vec()?,
                    other => {
                        return Err(FireError::DTypeMismatch(format!(
                            "one_hot() requires I32 or I64 indices, got {other}"
                        )));
                    }
                };
                let mut max_v = -1i64;
                for &v in &vals {
                    if v < 0 {
                        return Err(FireError::OutOfBounds(format!(
                            "one_hot(): index {v} must be non-negative"
                        )));
                    }
                    if v > max_v {
                        max_v = v;
                    }
                }
                usize::try_from(max_v.checked_add(1).ok_or_else(|| {
                    FireError::InvalidArgument("one_hot(): max index + 1 overflows i64".into())
                })?)
                .map_err(|_| {
                    FireError::InvalidArgument(
                        "one_hot(): inferred num_classes overflows usize".into(),
                    )
                })?
            }
        } else {
            num_classes as usize
        };

        let mut out_dims = self.dims().to_vec();
        out_dims.push(nc);
        let out_shape = Shape::try_new(&out_dims)?;
        let out_buf = self.with_view(|vx| fire_backend::run_one_hot(vx, nc))?;
        Ok(Self::from_storage_buffer(out_buf, out_shape, DType::I64))
    }

    /// Returns a 2D `I64` tensor of shape `[N, self.rank()]` listing the coordinates of all
    /// nonzero elements in row-major order, matching `torch.nonzero(self, as_tuple=False)`.
    pub fn nonzero(&self) -> FireResult<Self> {
        if self.device() == Device::Meta {
            return Err(FireError::InvalidArgument(
                "nonzero() is not supported on Meta device".into(),
            ));
        }
        let rank = self.rank();
        let numel = self.numel();
        if numel == 0 {
            return Tensor::zeros(&[0, rank], DType::I64, self.device());
        }

        crate::record_host_fallback(self.device());
        let is_nonzero: Vec<bool> = if self.dtype().is_floating_point() {
            self.to_f64_vec()?.into_iter().map(|v| v != 0.0).collect()
        } else {
            decode_bytes_to_i64(&self.to_bytes()?, self.dtype())?
                .into_iter()
                .map(|v| v != 0)
                .collect()
        };

        let dims = self.dims();
        let mut coords: Vec<i64> = Vec::new();
        let mut count = 0usize;
        let mut tmp = vec![0i64; rank];
        for (flat, &nz) in is_nonzero.iter().enumerate() {
            if !nz {
                continue;
            }
            count += 1;
            let mut rem = flat;
            for d in (0..rank).rev() {
                tmp[d] = (rem % dims[d]) as i64;
                rem /= dims[d];
            }
            coords.extend_from_slice(&tmp);
        }
        Tensor::from_i64(&coords, &[count, rank], self.device())
    }

    /// Returns `(unique_values, inverse_indices, counts)` matching `torch.unique`.
    ///
    /// Supports `I32`, `I64`, `F32`, `F64`, `F16`, `BF16`, `U8`, `I8`, and `Bool`.
    /// `inverse_indices` (when requested) has `I64` dtype and the exact shape of `self`;
    /// `counts` (when requested) has `I64` dtype and shape `[unique_values.numel()]`.
    pub fn unique(
        &self,
        sorted: bool,
        return_inverse: bool,
        return_counts: bool,
    ) -> FireResult<(Self, Option<Self>, Option<Self>)> {
        if self.device() == Device::Meta {
            return Err(FireError::InvalidArgument(
                "unique() is not supported on Meta device".into(),
            ));
        }
        let dt = self.dtype();
        if matches!(dt, DType::F8E4M3Fn | DType::F8E5M2) {
            return Err(FireError::DTypeMismatch(format!(
                "unique() does not support {dt}"
            )));
        }
        let numel = self.numel();
        if numel == 0 {
            let vals = Tensor::zeros(&[0], dt, self.device())?;
            let inv = if return_inverse {
                Some(Tensor::zeros(self.dims(), DType::I64, self.device())?)
            } else {
                None
            };
            let cnt = if return_counts {
                Some(Tensor::zeros(&[0], DType::I64, self.device())?)
            } else {
                None
            };
            return Ok((vals, inv, cnt));
        }

        crate::record_host_fallback(self.device());
        let mut inv = vec![0i64; numel];
        let mut counts: Vec<i64> = Vec::new();
        let uniq_len: usize;

        let val_bytes: Vec<u8> = if dt.is_floating_point() {
            let vals = self.to_f64_vec()?;
            let mut uniq: Vec<f64> = Vec::new();
            if sorted {
                let mut pairs: Vec<(f64, usize)> =
                    vals.into_iter().enumerate().map(|(i, v)| (v, i)).collect();
                pairs.sort_by(|&(a, _), &(b, _)| cmp_f64_unique(a, b));
                let mut prev_key: Option<u64> = None;
                for (v, orig_idx) in pairs {
                    if v.is_nan() {
                        let uid = uniq.len();
                        prev_key = None;
                        uniq.push(v);
                        counts.push(1);
                        inv[orig_idx] = uid as i64;
                    } else {
                        let key = canon_f64_key(v);
                        if prev_key == Some(key) {
                            let uid = uniq.len() - 1;
                            inv[orig_idx] = uid as i64;
                            counts[uid] += 1;
                        } else {
                            let uid = uniq.len();
                            prev_key = Some(key);
                            uniq.push(if v == 0.0 { 0.0 } else { v });
                            counts.push(1);
                            inv[orig_idx] = uid as i64;
                        }
                    }
                }
            } else {
                let mut seen: HashMap<u64, usize> = HashMap::new();
                for (orig_idx, v) in vals.into_iter().enumerate() {
                    if v.is_nan() {
                        let uid = uniq.len();
                        uniq.push(v);
                        counts.push(1);
                        inv[orig_idx] = uid as i64;
                    } else {
                        let key = canon_f64_key(v);
                        if let Some(&uid) = seen.get(&key) {
                            inv[orig_idx] = uid as i64;
                            counts[uid] += 1;
                        } else {
                            let uid = uniq.len();
                            seen.insert(key, uid);
                            uniq.push(if v == 0.0 { 0.0 } else { v });
                            counts.push(1);
                            inv[orig_idx] = uid as i64;
                        }
                    }
                }
            }
            uniq_len = uniq.len();
            let mut bytes = Vec::with_capacity(checked_byte_len(uniq_len, dt)?);
            for v in uniq {
                let (pat, width) = encode_scalar(v, dt);
                bytes.extend_from_slice(&pat[..width]);
            }
            bytes
        } else {
            let vals = decode_bytes_to_i64(&self.to_bytes()?, dt)?;
            let mut uniq: Vec<i64> = Vec::new();
            if sorted {
                let mut pairs: Vec<(i64, usize)> =
                    vals.into_iter().enumerate().map(|(i, v)| (v, i)).collect();
                pairs.sort_by_key(|&(v, _)| v);
                let mut prev: Option<i64> = None;
                for (v, orig_idx) in pairs {
                    if prev == Some(v) {
                        let uid = uniq.len() - 1;
                        inv[orig_idx] = uid as i64;
                        counts[uid] += 1;
                    } else {
                        let uid = uniq.len();
                        prev = Some(v);
                        uniq.push(v);
                        counts.push(1);
                        inv[orig_idx] = uid as i64;
                    }
                }
            } else {
                let mut seen: HashMap<i64, usize> = HashMap::new();
                for (orig_idx, v) in vals.into_iter().enumerate() {
                    if let Some(&uid) = seen.get(&v) {
                        inv[orig_idx] = uid as i64;
                        counts[uid] += 1;
                    } else {
                        let uid = uniq.len();
                        seen.insert(v, uid);
                        uniq.push(v);
                        counts.push(1);
                        inv[orig_idx] = uid as i64;
                    }
                }
            }
            uniq_len = uniq.len();
            let mut bytes = Vec::with_capacity(checked_byte_len(uniq_len, dt)?);
            for v in uniq {
                let (pat, width) = encode_scalar_i64(v, dt);
                bytes.extend_from_slice(&pat[..width]);
            }
            bytes
        };

        let uniq_tensor = Tensor::from_bytes(&val_bytes, &[uniq_len], dt, self.device())?;
        let inv_tensor = if return_inverse {
            Some(Tensor::from_i64(&inv, self.dims(), self.device())?)
        } else {
            None
        };
        let cnt_tensor = if return_counts {
            Some(Tensor::from_i64(&counts, &[uniq_len], self.device())?)
        } else {
            None
        };
        Ok((uniq_tensor, inv_tensor, cnt_tensor))
    }

    /// Counts frequency of each non-negative integer value in a 1D tensor, matching `torch.bincount`.
    ///
    /// Rejects non-1D inputs (`ShapeMismatch`), non-integer inputs (`DTypeMismatch`), and negative
    /// entries (`InvalidArgument`). Returns `I64` when unweighted, `F32` when weighted with `F32`,
    /// or `F64` for other weight dtypes (matching PyTorch `SummaryOps.cpp`).
    pub fn bincount(&self, weights: Option<&Tensor>, minlength: usize) -> FireResult<Self> {
        if self.rank() != 1 {
            return Err(FireError::ShapeMismatch(format!(
                "bincount() expects a 1D tensor, got shape {}",
                self.shape()
            )));
        }
        if !matches!(
            self.dtype(),
            DType::I32 | DType::I64 | DType::I8 | DType::U8
        ) {
            return Err(FireError::DTypeMismatch(format!(
                "bincount() requires an integer input tensor, got {}",
                self.dtype()
            )));
        }
        if self.device() == Device::Meta {
            return Err(FireError::InvalidArgument(
                "bincount() is not supported on Meta device".into(),
            ));
        }
        if let Some(w) = weights {
            validate_same_device("bincount", self, w)?;
            if w.shape() != self.shape() {
                return Err(FireError::ShapeMismatch(format!(
                    "bincount(): weights shape {} must match input shape {}",
                    w.shape(),
                    self.shape()
                )));
            }
        }

        if self.numel() == 0 {
            let out_dtype = match weights {
                None => DType::I64,
                Some(w) if w.dtype() == DType::F32 => DType::F32,
                Some(_) => DType::F64,
            };
            return Tensor::zeros(&[minlength], out_dtype, self.device());
        }

        crate::record_host_fallback(self.device());
        let vals = decode_bytes_to_i64(&self.to_bytes()?, self.dtype())?;
        let mut max_val = 0i64;
        for &v in &vals {
            if v < 0 {
                return Err(FireError::InvalidArgument(format!(
                    "bincount(): input must be non-negative, got {v}"
                )));
            }
            if v == i64::MAX {
                return Err(FireError::InvalidArgument(
                    "bincount(): maximum input value overflows i64".into(),
                ));
            }
            if v > max_val {
                max_val = v;
            }
        }
        let nbins = usize::try_from(max_val + 1)
            .map_err(|_| {
                FireError::InvalidArgument("bincount(): bin count overflows usize".into())
            })?
            .max(minlength);

        let Some(w) = weights else {
            let mut bins = vec![0i64; nbins];
            for v in vals {
                bins[v as usize] += 1;
            }
            return Tensor::from_i64(&bins, &[nbins], self.device());
        };

        if w.dtype() == DType::F32 {
            let ws = w.to_f32_vec()?;
            let mut bins = vec![0.0f32; nbins];
            for (&idx, &wv) in vals.iter().zip(&ws) {
                bins[idx as usize] += wv;
            }
            Tensor::from_f32(&bins, &[nbins], self.device())
        } else {
            let ws: Vec<f64> = if w.dtype().is_floating_point() {
                w.to_f64_vec()?
            } else {
                decode_bytes_to_i64(&w.to_bytes()?, w.dtype())?
                    .into_iter()
                    .map(|x| x as f64)
                    .collect()
            };
            let mut bins = vec![0.0f64; nbins];
            for (&idx, &wv) in vals.iter().zip(&ws) {
                bins[idx as usize] += wv;
            }
            Tensor::from_f64(&bins, &[nbins], self.device())
        }
    }
}

#[cfg(test)]
mod tests {
    use fire_types::{DType, Device, FireResult};

    use crate::autograd::grad_ext;
    use crate::tensor::Tensor;

    fn assert_close(label: &str, got: &[f32], expected: &[f32], tol: f32) {
        assert_eq!(got.len(), expected.len(), "{label}: len mismatch");
        for (i, (&a, &b)) in got.iter().zip(expected).enumerate() {
            assert!(
                (a - b).abs() <= tol,
                "{label}[{i}]: got {a}, expected {b} (diff={}, tol={tol})",
                (a - b).abs()
            );
        }
    }

    #[test]
    fn empty_weighted_bincount_matches_pytorch_dtypes() -> FireResult<()> {
        let empty = Tensor::zeros(&[0], DType::I64, Device::Cpu)?;
        let unweighted = empty.bincount(None, 3)?;
        assert_eq!(unweighted.dtype(), DType::I64);
        assert_eq!(unweighted.dims(), &[3]);

        let w_f32 = Tensor::zeros(&[0], DType::F32, Device::Cpu)?;
        let out_f32 = empty.bincount(Some(&w_f32), 3)?;
        assert_eq!(out_f32.dtype(), DType::F32);
        assert_eq!(out_f32.dims(), &[3]);

        let w_f64 = Tensor::zeros(&[0], DType::F64, Device::Cpu)?;
        let out_f64 = empty.bincount(Some(&w_f64), 3)?;
        assert_eq!(out_f64.dtype(), DType::F64);
        assert_eq!(out_f64.dims(), &[3]);

        let w_i32 = Tensor::zeros(&[0], DType::I32, Device::Cpu)?;
        let out_i32 = empty.bincount(Some(&w_i32), 2)?;
        assert_eq!(out_i32.dtype(), DType::F64);
        assert_eq!(out_i32.dims(), &[2]);
        Ok(())
    }

    #[test]
    fn unique_keeps_multiple_nans_distinct_sorted_and_unsorted() -> FireResult<()> {
        let t = Tensor::from_f32(
            &[f32::NAN, 1.0, f32::NAN, 1.0, -0.0, 0.0],
            &[6],
            Device::Cpu,
        )?;

        // Sorted: [0.0, 1.0, NaN, NaN], counts=[2, 2, 1, 1], inv=[2, 1, 3, 1, 0, 0]
        let (u_s, inv_s, cnt_s) = t.unique(true, true, true)?;
        let uv = u_s.to_f32_vec()?;
        assert_eq!(uv.len(), 4);
        assert_eq!(uv[0], 0.0);
        assert_eq!(uv[1], 1.0);
        assert!(uv[2].is_nan());
        assert!(uv[3].is_nan());
        assert_eq!(cnt_s.expect("cnt_s").to_i64_vec()?, vec![2, 2, 1, 1]);
        assert_eq!(inv_s.expect("inv_s").to_i64_vec()?, vec![2, 1, 3, 1, 0, 0]);

        // Unsorted: [NaN, 1.0, NaN, 0.0], counts=[1, 2, 1, 2], inv=[0, 1, 2, 1, 3, 3]
        let (u_u, inv_u, cnt_u) = t.unique(false, true, true)?;
        let uv_u = u_u.to_f32_vec()?;
        assert_eq!(uv_u.len(), 4);
        assert!(uv_u[0].is_nan());
        assert_eq!(uv_u[1], 1.0);
        assert!(uv_u[2].is_nan());
        assert_eq!(uv_u[3], 0.0);
        assert_eq!(cnt_u.expect("cnt_u").to_i64_vec()?, vec![1, 2, 1, 2]);
        assert_eq!(inv_u.expect("inv_u").to_i64_vec()?, vec![0, 1, 2, 1, 3, 3]);
        Ok(())
    }

    #[test]
    fn cumprod_create_graph_second_order_nonzero_and_with_zeros() -> FireResult<()> {
        // y = cumprod([x0, x1, x2]) = [x0, x0*x1, x0*x1*x2], L = sum(y)
        // g1 = [1 + x1 + x1*x2, x0 + x0*x2, x0*x1]
        // d(sum(g1))/dx = [1 + x2 + x1, 1 + x2 + x0, x1 + x0]
        let x_nz = Tensor::from_f32(&[2.0, 3.0, 4.0], &[3], Device::Cpu)?.with_requires_grad(true);
        let y_nz = x_nz.cumprod(0)?.sum_dims(&[], false)?;
        let g1_nz = grad_ext(
            &[y_nz],
            std::slice::from_ref(&x_nz),
            None,
            false,
            true,
            false,
        )?[0]
            .clone()
            .expect("g1_nz");
        assert!(g1_nz.requires_grad());
        assert_close(
            "cumprod.nz.g1",
            &g1_nz.to_f32_vec()?,
            &[16.0, 10.0, 6.0],
            1e-4,
        );
        let g2_nz = grad_ext(
            &[g1_nz.sum_dims(&[], false)?],
            &[x_nz],
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .expect("g2_nz");
        assert_close(
            "cumprod.nz.g2",
            &g2_nz.to_f32_vec()?,
            &[8.0, 7.0, 5.0],
            1e-4,
        );

        // With zero in lane: x = [2.0, 0.0, 3.0]
        // g1 = [1 + 0 + 0, 2 + 6, 0] = [1, 8, 0]
        // d(sum(g1))/dx = [1 + 3 + 0, 1 + 3 + 2, 0 + 2] = [4, 6, 2]
        let x_z = Tensor::from_f32(&[2.0, 0.0, 3.0], &[3], Device::Cpu)?.with_requires_grad(true);
        let y_z = x_z.cumprod(0)?.sum_dims(&[], false)?;
        let g1_z = grad_ext(&[y_z], std::slice::from_ref(&x_z), None, false, true, false)?[0]
            .clone()
            .expect("g1_z");
        assert!(g1_z.requires_grad());
        assert_close("cumprod.z.g1", &g1_z.to_f32_vec()?, &[1.0, 8.0, 0.0], 1e-4);
        let g2_z = grad_ext(
            &[g1_z.sum_dims(&[], false)?],
            &[x_z],
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .expect("g2_z");
        assert_close("cumprod.z.g2", &g2_z.to_f32_vec()?, &[4.0, 6.0, 2.0], 1e-4);
        Ok(())
    }

    #[test]
    fn roll_backward_handles_isize_min_without_wrapping_bug() -> FireResult<()> {
        // Length 5: isize::MIN on 64-bit is -2^63; (-2^63) mod 5 = 2, inverse shift is 3.
        let x = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0], &[5], Device::Cpu)?
            .with_requires_grad(true);
        let w = Tensor::from_f32(&[10.0, 20.0, 30.0, 40.0, 50.0], &[5], Device::Cpu)?;

        let y = x.roll(&[isize::MIN], Some(&[0]))?;
        let shift = (isize::MIN as i128).rem_euclid(5) as usize;
        let mut expected_gx = vec![0.0f32; 5];
        let w_vals = w.to_f32_vec()?;
        for i in 0..5 {
            expected_gx[i] = w_vals[(i + shift) % 5];
        }
        y.mul(&w)?.sum_dims(&[], false)?.backward()?;
        assert_close(
            "roll.isize_min.dim",
            &x.grad().expect("gx").to_f32_vec()?,
            &expected_gx,
            1e-5,
        );

        let x_flat = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0], &[5], Device::Cpu)?
            .with_requires_grad(true);
        let y_flat = x_flat.roll(&[isize::MIN], None)?;
        y_flat.mul(&w)?.sum_dims(&[], false)?.backward()?;
        assert_close(
            "roll.isize_min.flat",
            &x_flat.grad().expect("gx_flat").to_f32_vec()?,
            &expected_gx,
            1e-5,
        );
        Ok(())
    }

    #[test]
    fn einsum_path_greedy_chooses_optimal_chain_order_and_reduces_flops() -> FireResult<()> {
        // Chain `ab,bc,cd->ad`: [50, 100] x [100, 100] x [100, 2]
        // Left-to-right (0, 1) then (0, 1): 2*50*100*100 + 2*50*100*2 = 1,020,000 FLOPs (intermediate 5000).
        // Optimal (1, 2) then (0, 1):       2*100*100*2  + 2*50*100*2 =    60,000 FLOPs (intermediate 200).
        let a = Tensor::zeros(&[50, 100], DType::F32, Device::Meta)?;
        let b = Tensor::zeros(&[100, 100], DType::F32, Device::Meta)?;
        let c = Tensor::zeros(&[100, 2], DType::F32, Device::Meta)?;
        let path = super::einsum_path("ab,bc,cd->ad", &[&a, &b, &c])?;
        assert_eq!(path.pairs, vec![(1, 2), (0, 1)]);
        assert_eq!(path.largest_intermediate, 200);
        assert_eq!(path.optimized_flops, 60_000);
        assert!(path.optimized_flops * 10 < path.naive_flops);

        // Symmetric bottleneck chain [2, 100] x [100, 100] x [100, 2]:
        // Avoids outer product (0, 2), keeps largest_intermediate == 200, beats naive_flops.
        let sa = Tensor::zeros(&[2, 100], DType::F32, Device::Meta)?;
        let sb = Tensor::zeros(&[100, 100], DType::F32, Device::Meta)?;
        let sc = Tensor::zeros(&[100, 2], DType::F32, Device::Meta)?;
        let spath = super::einsum_path("ab,bc,cd->ad", &[&sa, &sb, &sc])?;
        assert_ne!(spath.pairs[0], (0, 2));
        assert_eq!(spath.largest_intermediate, 200);
        assert_eq!(spath.optimized_flops, 40_800);
        assert!(spath.optimized_flops < spath.naive_flops);

        // 4-operand chain `ab,bc,cd,de->ae`: [32, 64] x [64, 64] x [64, 8] x [8, 2]
        // Greedy (mem_delta, flops) contracts (1, 2) first (mem_delta=-4096, flops=65_536 vs
        // (0, 1) mem_delta=-4096, flops=262_144), achieving >80x FLOP reduction vs naive.
        let m0 = Tensor::zeros(&[32, 64], DType::F32, Device::Meta)?;
        let m1 = Tensor::zeros(&[64, 64], DType::F32, Device::Meta)?;
        let m2 = Tensor::zeros(&[64, 8], DType::F32, Device::Meta)?;
        let m3 = Tensor::zeros(&[8, 2], DType::F32, Device::Meta)?;
        let p4 = super::einsum_path("ab,bc,cd,de->ae", &[&m0, &m1, &m2, &m3])?;
        assert_eq!(p4.pairs[0], (1, 2));
        assert_eq!(p4.largest_intermediate, 512);
        assert_eq!(p4.optimized_flops, 99_328);
        assert!(p4.optimized_flops * 50 < p4.naive_flops);

        // Tail-bottleneck 4-operand chain `[4, 8] x [8, 16] x [16, 64] x [64, 2]`:
        // Greedy contracts (2, 3) first (mem_delta=-1120), keeping largest_intermediate == 32.
        let t0 = Tensor::zeros(&[4, 8], DType::F32, Device::Meta)?;
        let t1 = Tensor::zeros(&[8, 16], DType::F32, Device::Meta)?;
        let t2 = Tensor::zeros(&[16, 64], DType::F32, Device::Meta)?;
        let t3 = Tensor::zeros(&[64, 2], DType::F32, Device::Meta)?;
        let pt = super::einsum_path("ab,bc,cd,de->ae", &[&t0, &t1, &t2, &t3])?;
        assert_eq!(pt.pairs[0], (2, 3));
        assert_eq!(pt.largest_intermediate, 32);
        assert_eq!(pt.optimized_flops, 4_736);
        assert!(pt.optimized_flops * 50 < pt.naive_flops);

        // Prefers contracting shared indices over outer product for `i,j,ij->`.
        let vi = Tensor::zeros(&[10], DType::F32, Device::Meta)?;
        let vj = Tensor::zeros(&[10], DType::F32, Device::Meta)?;
        let mij = Tensor::zeros(&[10, 10], DType::F32, Device::Meta)?;
        let p_outer = super::einsum_path("i,j,ij->", &[&vi, &vj, &mij])?;
        assert_ne!(p_outer.pairs[0], (0, 1));
        assert_eq!(p_outer.largest_intermediate, 10);

        // Single-operand reduction and 2-operand matmul.
        let p1 = super::einsum_path("ij->i", &[&mij])?;
        assert!(p1.pairs.is_empty());
        assert_eq!(p1.optimized_flops, 100);
        let p2 = super::einsum_path("ab,bc->ac", &[&a, &b])?;
        assert_eq!(p2.pairs, vec![(0, 1)]);
        assert_eq!(p2.optimized_flops, p2.naive_flops);
        Ok(())
    }

    #[test]
    fn einsum_multi_operand_greedy_parity_gradcheck_and_igpu_zero_fallback() -> FireResult<()> {
        use crate::ops::gradcheck::{gradcheck, GradcheckConfig};

        // 4-operand chain with asymmetric dims forcing non-left-to-right contraction order.
        let a = Tensor::from_f64(
            &(0..20).map(|i| (i as f64) * 0.11 - 0.9).collect::<Vec<_>>(),
            &[4, 5],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        let b = Tensor::from_f64(
            &(0..30).map(|i| (i as f64) * 0.07 - 1.0).collect::<Vec<_>>(),
            &[5, 6],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        let c = Tensor::from_f64(
            &(0..18).map(|i| (i as f64) * 0.13 - 0.6).collect::<Vec<_>>(),
            &[6, 3],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        let d = Tensor::from_f64(
            &(0..6).map(|i| (i as f64) * 0.21 - 0.4).collect::<Vec<_>>(),
            &[3, 2],
            Device::Cpu,
        )?
        .with_requires_grad(true);

        let path = super::einsum_path("ab,bc,cd,de->ae", &[&a, &b, &c, &d])?;
        assert_eq!(path.pairs[0], (1, 2));
        assert!(path.optimized_flops < path.naive_flops);

        let out = super::einsum("ab,bc,cd,de->ae", &[&a, &b, &c, &d])?;
        let manual = a.matmul(&b)?.matmul(&c)?.matmul(&d)?;
        assert_eq!(out.dims(), &[4, 2]);
        for (i, (&got, &exp)) in out
            .to_f64_vec()?
            .iter()
            .zip(&manual.to_f64_vec()?)
            .enumerate()
        {
            assert!(
                (got - exp).abs() < 1e-11,
                "einsum 4-chain[{i}]: got {got}, expected {exp}"
            );
        }

        gradcheck(
            |ins| super::einsum("ab,bc,cd,de->ae", &[&ins[0], &ins[1], &ins[2], &ins[3]]),
            &[&a, &b, &c, &d],
            GradcheckConfig::default(),
        )?;

        // Hadamard + contraction: `ab,ab,bc->ac`.
        let h1 = Tensor::from_f64(&[0.5, -1.0, 2.0, 0.3, -0.7, 1.2], &[2, 3], Device::Cpu)?
            .with_requires_grad(true);
        let h2 = Tensor::from_f64(&[1.1, 0.4, -0.6, 0.8, -0.2, 1.5], &[2, 3], Device::Cpu)?
            .with_requires_grad(true);
        let h3 = Tensor::from_f64(&[0.2, -0.5, 1.3, 0.7, -1.1, 0.9], &[3, 2], Device::Cpu)?
            .with_requires_grad(true);
        let h_out = super::einsum("ab,ab,bc->ac", &[&h1, &h2, &h3])?;
        let h_ref = h1.mul(&h2)?.matmul(&h3)?;
        for (&got, &exp) in h_out.to_f64_vec()?.iter().zip(&h_ref.to_f64_vec()?) {
            assert!((got - exp).abs() < 1e-11);
        }
        gradcheck(
            |ins| super::einsum("ab,ab,bc->ac", &[&ins[0], &ins[1], &ins[2]]),
            &[&h1, &h2, &h3],
            GradcheckConfig::default(),
        )?;

        // Live OpenCL iGPU zero-fallback parity check.
        if fire_backend::igpu_is_available() {
            let ga = a
                .to_dtype(DType::F32)?
                .to_device(Device::Igpu)?
                .with_requires_grad(true);
            let gb = b
                .to_dtype(DType::F32)?
                .to_device(Device::Igpu)?
                .with_requires_grad(true);
            let gc = c
                .to_dtype(DType::F32)?
                .to_device(Device::Igpu)?
                .with_requires_grad(true);
            let gd = d
                .to_dtype(DType::F32)?
                .to_device(Device::Igpu)?
                .with_requires_grad(true);

            let fb_before = fire_backend::execution_stats().cpu_fallback_ops;
            let gout = super::einsum("ab,bc,cd,de->ae", &[&ga, &gb, &gc, &gd])?;
            gout.sum_dims(&[], false)?.backward()?;
            let fb_after = fire_backend::execution_stats().cpu_fallback_ops;
            assert_eq!(
                fb_after - fb_before,
                0,
                "multi-operand einsum forward+backward on iGPU must have cpu_fallback_ops == 0"
            );

            let expected_f32: Vec<f32> =
                manual.to_f64_vec()?.into_iter().map(|v| v as f32).collect();
            assert_close(
                "igpu.einsum.4chain",
                &gout.to_f32_vec()?,
                &expected_f32,
                1e-3,
            );
        }
        Ok(())
    }

    #[test]
    fn einsum_contract_pair_overflow_returns_err() -> FireResult<()> {
        let huge = (1usize << (usize::BITS / 2)) + 1;
        let a_zero = Tensor::empty(&[0, huge, huge], DType::F32, Device::Meta)?;
        let b_small = Tensor::empty(&[0, 2], DType::F32, Device::Meta)?;

        // Overflows `m` (left_only = i * j).
        let err_m = super::einsum("kij,kl->ijl", &[&a_zero, &b_small])
            .expect_err("overflow in m must return InvalidArgument");
        assert!(
            matches!(err_m, fire_types::FireError::InvalidArgument(ref s) if s.contains("overflow")),
            "unexpected m overflow error: {err_m:?}"
        );

        // Overflows `n` (right_only = j * l).
        let err_n = super::einsum("ki,kjl->ijl", &[&b_small, &a_zero])
            .expect_err("overflow in n must return InvalidArgument");
        assert!(
            matches!(err_n, fire_types::FireError::InvalidArgument(ref s) if s.contains("overflow")),
            "unexpected n overflow error: {err_n:?}"
        );

        // Overflows `k` (contracted = j * k).
        let err_k = super::einsum("ijk,ljk->il", &[&a_zero, &a_zero])
            .expect_err("overflow in k must return InvalidArgument");
        assert!(
            matches!(err_k, fire_types::FireError::InvalidArgument(ref s) if s.contains("overflow")),
            "unexpected k overflow error: {err_k:?}"
        );
        Ok(())
    }
}
