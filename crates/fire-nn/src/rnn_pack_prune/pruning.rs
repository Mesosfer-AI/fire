//! Structured and unstructured weight pruning (`PruningState`, `l1_unstructured`,
//! `ln_structured`, `random_unstructured`, `remove_prune`).

use std::cmp::Ordering;

use fire_tensor::{no_grad, Tensor};
use fire_types::{DType, Device, FireError, FireResult, Generator};

/// Parameter pruning state holding the unpruned `orig` tensor and binary `mask` tensor
/// (`0.0` / `1.0`), matching PyTorch `torch.nn.utils.prune` (`weight_orig` / `weight_mask`).
#[derive(Debug, Clone)]
pub struct PruningState {
    pub orig: Tensor,
    pub mask: Tensor,
}

fn validate_prune_common(op: &str, weight: &Tensor, amount: f64) -> FireResult<()> {
    if !amount.is_finite() || !(0.0..=1.0).contains(&amount) {
        return Err(FireError::InvalidArgument(format!(
            "{op}: amount must be finite and in [0.0, 1.0], got {amount}"
        )));
    }
    if !weight.dtype().is_floating_point() {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: requires floating-point weight tensor, got {}",
            weight.dtype()
        )));
    }
    Ok(())
}

/// Matches Python `round(amount * total)` (IEEE round-half-to-even) used by `torch.nn.utils.prune`.
#[inline]
fn compute_nparams_to_prune(amount: f64, total: usize) -> usize {
    let raw = (amount * (total as f64)).round_ties_even();
    if raw <= 0.0 {
        0
    } else {
        (raw as usize).min(total)
    }
}

/// Ascending magnitude comparison with NaNs ordered last and ties broken by lower index,
/// matching `torch.topk(..., largest=False)`.
#[inline]
fn cmp_score_asc(a_idx: usize, a_val: f64, b_idx: usize, b_val: f64) -> Ordering {
    match (a_val.is_nan(), b_val.is_nan()) {
        (true, true) => a_idx.cmp(&b_idx),
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => a_val
            .partial_cmp(&b_val)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a_idx.cmp(&b_idx)),
    }
}

fn build_mask_tensor(
    keep: &[bool],
    shape: &[usize],
    dtype: DType,
    device: Device,
) -> FireResult<Tensor> {
    no_grad(|| {
        if dtype == DType::F64 {
            let vals: Vec<f64> = keep.iter().map(|&k| if k { 1.0 } else { 0.0 }).collect();
            Tensor::from_f64(&vals, shape, device)
        } else {
            let vals: Vec<f32> = keep.iter().map(|&k| if k { 1.0 } else { 0.0 }).collect();
            let m = Tensor::from_f32(&vals, shape, device)?;
            if dtype == DType::F32 {
                Ok(m)
            } else {
                m.to_dtype(dtype)
            }
        }
    })
}

fn finalize_prune(weight: &Tensor, mask: Tensor) -> FireResult<(Tensor, PruningState)> {
    let pruned = weight.mul(&mask)?;
    Ok((
        pruned,
        PruningState {
            orig: weight.clone(),
            mask,
        },
    ))
}

/// Prunes the `round_ties_even(amount * weight.numel())` smallest `|w|` entries to zero,
/// matching `torch.nn.utils.prune.l1_unstructured`.
pub fn l1_unstructured(weight: &Tensor, amount: f64) -> FireResult<(Tensor, PruningState)> {
    validate_prune_common("l1_unstructured", weight, amount)?;
    let numel = weight.numel();
    let n_prune = compute_nparams_to_prune(amount, numel);
    let (dtype, device) = (weight.dtype(), weight.device());

    if n_prune == 0 || numel == 0 || device == Device::Meta {
        let mask = no_grad(|| Tensor::ones(weight.dims(), dtype, device))?;
        return finalize_prune(weight, mask);
    }
    if n_prune == numel {
        let mask = no_grad(|| Tensor::zeros(weight.dims(), dtype, device))?;
        return finalize_prune(weight, mask);
    }

    let vals = weight.to_f64_vec()?;
    let mut order: Vec<usize> = (0..numel).collect();
    order.sort_by(|&a, &b| cmp_score_asc(a, vals[a].abs(), b, vals[b].abs()));

    let mut keep = vec![true; numel];
    for &idx in &order[..n_prune] {
        keep[idx] = false;
    }
    let mask = build_mask_tensor(&keep, weight.dims(), dtype, device)?;
    finalize_prune(weight, mask)
}

/// Prunes entire slices along `dim` with the smallest `L_n` norm,
/// matching `torch.nn.utils.prune.ln_structured`.
pub fn ln_structured(
    weight: &Tensor,
    amount: f64,
    n: f64,
    dim: isize,
) -> FireResult<(Tensor, PruningState)> {
    validate_prune_common("ln_structured", weight, amount)?;
    if n.is_nan() {
        return Err(FireError::InvalidArgument(
            "ln_structured: norm order n must not be NaN".into(),
        ));
    }
    if weight.rank() == 0 {
        return Err(FireError::ShapeMismatch(
            "ln_structured requires weight tensor with rank >= 1, got 0-D scalar".into(),
        ));
    }
    let d = weight.shape().resolve_dim(dim)?;
    let dim_size = weight.dims()[d];
    let n_prune = compute_nparams_to_prune(amount, dim_size);
    let (dtype, device) = (weight.dtype(), weight.device());

    if n_prune == 0 || weight.numel() == 0 || device == Device::Meta {
        let mask = no_grad(|| Tensor::ones(weight.dims(), dtype, device))?;
        return finalize_prune(weight, mask);
    }
    if n_prune == dim_size {
        let mask = no_grad(|| Tensor::zeros(weight.dims(), dtype, device))?;
        return finalize_prune(weight, mask);
    }

    let vals = weight.to_f64_vec()?;
    let outer: usize = weight.dims()[..d].iter().copied().product();
    let inner: usize = weight.dims()[d + 1..].iter().copied().product();
    let slice_elems = outer * inner;

    let mut norms = vec![0.0f64; dim_size];
    for (k, norm_slot) in norms.iter_mut().enumerate() {
        if slice_elems == 0 {
            *norm_slot = 0.0;
            continue;
        }
        if n == f64::INFINITY {
            let mut acc = 0.0f64;
            for o in 0..outer {
                let base = (o * dim_size + k) * inner;
                for i in 0..inner {
                    let v = vals[base + i].abs();
                    if v.is_nan() || v > acc {
                        acc = v;
                    }
                }
            }
            *norm_slot = acc;
        } else if n == f64::NEG_INFINITY {
            let mut acc = f64::INFINITY;
            for o in 0..outer {
                let base = (o * dim_size + k) * inner;
                for i in 0..inner {
                    let v = vals[base + i].abs();
                    if v.is_nan() || v < acc {
                        acc = v;
                    }
                }
            }
            *norm_slot = acc;
        } else if n == 0.0 {
            let mut count = 0usize;
            for o in 0..outer {
                let base = (o * dim_size + k) * inner;
                for i in 0..inner {
                    if vals[base + i] != 0.0 {
                        count += 1;
                    }
                }
            }
            *norm_slot = count as f64;
        } else if (n - 1.0).abs() == 0.0 {
            let mut acc = 0.0f64;
            for o in 0..outer {
                let base = (o * dim_size + k) * inner;
                for i in 0..inner {
                    acc += vals[base + i].abs();
                }
            }
            *norm_slot = acc;
        } else if (n - 2.0).abs() == 0.0 {
            let mut acc = 0.0f64;
            for o in 0..outer {
                let base = (o * dim_size + k) * inner;
                for i in 0..inner {
                    let v = vals[base + i];
                    acc += v * v;
                }
            }
            *norm_slot = acc.sqrt();
        } else {
            let mut acc = 0.0f64;
            let mut has_zero = false;
            for o in 0..outer {
                let base = (o * dim_size + k) * inner;
                for i in 0..inner {
                    let a = vals[base + i].abs();
                    if a == 0.0 && n < 0.0 {
                        has_zero = true;
                    } else {
                        acc += a.powf(n);
                    }
                }
            }
            *norm_slot = if has_zero && !acc.is_nan() {
                0.0
            } else {
                acc.powf(1.0 / n)
            };
        }
    }

    let mut order: Vec<usize> = (0..dim_size).collect();
    order.sort_by(|&a, &b| cmp_score_asc(a, norms[a], b, norms[b]));

    let mut keep_slice = vec![true; dim_size];
    for &idx in &order[..n_prune] {
        keep_slice[idx] = false;
    }

    // Broadcast slice mask to full weight shape so `state.mask.shape() == weight.shape()`.
    let mut mask_shape = vec![1usize; weight.rank()];
    mask_shape[d] = dim_size;
    let mask_1d = build_mask_tensor(&keep_slice, &mask_shape, dtype, device)?;
    let mask = no_grad(|| mask_1d.expand(weight.dims())?.contiguous())?;
    finalize_prune(weight, mask)
}

/// Randomly prunes `round_ties_even(amount * weight.numel())` elements without replacement using `rng`,
/// matching `torch.nn.utils.prune.random_unstructured`.
pub fn random_unstructured(
    weight: &Tensor,
    amount: f64,
    rng: &mut Generator,
) -> FireResult<(Tensor, PruningState)> {
    validate_prune_common("random_unstructured", weight, amount)?;
    let numel = weight.numel();
    let n_prune = compute_nparams_to_prune(amount, numel);
    let (dtype, device) = (weight.dtype(), weight.device());

    if n_prune == 0 || numel == 0 || device == Device::Meta {
        let mask = no_grad(|| Tensor::ones(weight.dims(), dtype, device))?;
        return finalize_prune(weight, mask);
    }
    if n_prune == numel {
        let mask = no_grad(|| Tensor::zeros(weight.dims(), dtype, device))?;
        return finalize_prune(weight, mask);
    }

    let mut indices: Vec<usize> = (0..numel).collect();
    for i in 0..n_prune {
        let j = rng.next_i64_range(i as i64, numel as i64) as usize;
        indices.swap(i, j);
    }
    let mut keep = vec![true; numel];
    for &idx in &indices[..n_prune] {
        keep[idx] = false;
    }
    let mask = build_mask_tensor(&keep, weight.dims(), dtype, device)?;
    finalize_prune(weight, mask)
}

/// Permanently materializes `orig * mask` into a detached leaf tensor (preserving `orig`'s
/// `requires_grad` flag), matching `torch.nn.utils.prune.remove`.
pub fn remove_prune(state: &PruningState) -> FireResult<Tensor> {
    let materialized = no_grad(|| state.orig.mul(&state.mask))?;
    if state.orig.requires_grad() && materialized.dtype().is_floating_point() {
        materialized.with_requires_grad_checked(true)
    } else {
        Ok(materialized)
    }
}
