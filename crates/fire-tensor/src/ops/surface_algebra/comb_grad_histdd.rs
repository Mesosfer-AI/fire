//! Combinatorics (`combinations`), numerical finite-difference calculus (`gradient`), and
//! multidimensional histograms (`histogramdd`).

use std::sync::Arc;

use fire_types::{DType, Device, FireError, FireResult};

use super::ternary_blas_cross::{validate_float_or_complex, ZeroInputsBackward};
use crate::autograd::{is_grad_enabled, no_grad, SavedSlot};
use crate::ops::{scalar_const_f64_like, validate_float_dtype};
use crate::tensor::factories::encode_scalar;
use crate::tensor::{checked_byte_len, Tensor};

/// Concatenates tensors along `dim`, preserving autograd for both real floating-point and complex
/// dtypes.
fn cat_differentiable(tensors: &[&Tensor], dim: isize) -> FireResult<Tensor> {
    let Some(&first) = tensors.first() else {
        return Err(FireError::InvalidArgument(
            "cat_differentiable(): expects a non-empty tensor slice".into(),
        ));
    };
    if first.dtype().is_complex() && is_grad_enabled() && tensors.iter().any(|t| t.requires_grad())
    {
        let d = first.shape().resolve_dim(dim)?;
        let mut real_parts = Vec::with_capacity(tensors.len());
        for &t in tensors {
            real_parts.push(t.view_as_real()?);
        }
        let refs: Vec<&Tensor> = real_parts.iter().collect();
        return Tensor::cat(&refs, d as isize)?.view_as_complex();
    }
    Tensor::cat(tensors, dim)
}

/// Greatest common divisor for overflow-safe binomial coefficient computation.
#[inline]
fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Computes exact `C(n, r)` with checked overflow protection.
fn checked_binomial(n: usize, r: usize) -> FireResult<usize> {
    if r > n {
        return Ok(0);
    }
    let k = r.min(n - r);
    let mut acc: u128 = 1;
    for i in 1..=k {
        let num = (n - k + i) as u128;
        let den = i as u128;
        let g = gcd_u128(acc, den);
        acc = (acc / g)
            .checked_mul(num / (den / g))
            .ok_or_else(|| FireError::InvalidArgument("combinations(): count overflow".into()))?;
    }
    usize::try_from(acc)
        .map_err(|_| FireError::InvalidArgument("combinations(): count overflows usize".into()))
}

/// Generates all length-`r` combinations of elements from 1-D tensor `input` in exact
/// lexicographic order, returning shape `[num_combos, r]` of the same dtype and device,
/// matching `torch.combinations`.
///
/// Uses native `take_along_dim` + `reshape` so OpenCL iGPU execution incurs zero CPU fallback
/// and preserves autograd for floating-point inputs.
pub fn combinations(input: &Tensor, r: usize, with_replacement: bool) -> FireResult<Tensor> {
    if input.rank() != 1 {
        return Err(FireError::InvalidArgument(format!(
            "combinations(): expected a 1D tensor, got shape {}",
            input.shape()
        )));
    }
    let n = input.dims()[0];
    let dtype = input.dtype();
    let device = input.device();

    if r == 0 {
        return Tensor::zeros(&[0], dtype, device);
    }
    if n == 0 || (!with_replacement && r > n) {
        let out = Tensor::zeros(&[0, r], dtype, device)?;
        if is_grad_enabled() && input.requires_grad() && dtype.supports_autograd() {
            return Ok(out.attach_grad_fn(Arc::new(ZeroInputsBackward {
                inputs: SavedSlot::new(vec![input.clone()]),
            })));
        }
        return Ok(out);
    }

    let num_combos = if with_replacement {
        let top = n
            .checked_add(r - 1)
            .ok_or_else(|| FireError::InvalidArgument("combinations(): size overflow".into()))?;
        checked_binomial(top, r)?
    } else {
        checked_binomial(n, r)?
    };
    let total_indices = num_combos.checked_mul(r).ok_or_else(|| {
        FireError::InvalidArgument("combinations(): output numel overflow".into())
    })?;

    if device == Device::Meta {
        return Tensor::zeros(&[num_combos, r], dtype, Device::Meta);
    }

    let mut cur: Vec<usize> = if with_replacement {
        vec![0usize; r]
    } else {
        (0..r).collect()
    };

    let idx_tensor = if n <= i32::MAX as usize {
        let mut flat = Vec::with_capacity(total_indices);
        loop {
            for &c in &cur {
                flat.push(c as i32);
            }
            let mut pos = None;
            for i in (0..r).rev() {
                let limit = if with_replacement { n - 1 } else { n - r + i };
                if cur[i] < limit {
                    pos = Some(i);
                    break;
                }
            }
            let Some(p) = pos else {
                break;
            };
            cur[p] += 1;
            for j in (p + 1)..r {
                cur[j] = if with_replacement {
                    cur[p]
                } else {
                    cur[j - 1] + 1
                };
            }
        }
        Tensor::from_i32(&flat, &[total_indices], device)?
    } else {
        let mut flat = Vec::with_capacity(total_indices);
        loop {
            for &c in &cur {
                let c_i64 = i64::try_from(c).map_err(|_| {
                    FireError::InvalidArgument("combinations(): index overflows i64".into())
                })?;
                flat.push(c_i64);
            }
            let mut pos = None;
            for i in (0..r).rev() {
                let limit = if with_replacement { n - 1 } else { n - r + i };
                if cur[i] < limit {
                    pos = Some(i);
                    break;
                }
            }
            let Some(p) = pos else {
                break;
            };
            cur[p] += 1;
            for j in (p + 1)..r {
                cur[j] = if with_replacement {
                    cur[p]
                } else {
                    cur[j - 1] + 1
                };
            }
        }
        Tensor::from_i64(&flat, &[total_indices], device)?
    };

    input
        .take_along_dim(&idx_tensor, 0)?
        .reshape(&[num_combos, r])
}

/// Estimates the partial derivatives of `input` along `dims` (defaults to all dimensions) using
/// second-order centered differences in the interior and first- or second-order (`edge_order` in
/// `{1, 2}`) one-sided differences at the boundaries, matching `torch.gradient`.
///
/// Composed strictly from differentiable `narrow`, arithmetic, and `cat` primitives so both
/// forward and backward execute with zero CPU fallback on OpenCL iGPU.
pub fn gradient(
    input: &Tensor,
    spacing: Option<&[f64]>,
    dims: Option<&[isize]>,
    edge_order: usize,
) -> FireResult<Vec<Tensor>> {
    validate_float_or_complex("gradient", input)?;
    if edge_order != 1 && edge_order != 2 {
        return Err(FireError::InvalidArgument(format!(
            "gradient(): edge_order must be 1 or 2, got {edge_order}"
        )));
    }

    let rank = input.rank();
    let resolved_dims: Vec<usize> = match dims {
        None => (0..rank).collect(),
        Some(raw_dims) => {
            let mut seen = vec![false; rank];
            let mut out = Vec::with_capacity(raw_dims.len());
            for &raw_d in raw_dims {
                let d = input.shape().resolve_dim(raw_d)?;
                if seen[d] {
                    return Err(FireError::InvalidArgument(format!(
                        "gradient(): duplicate dimension {raw_d} (resolved {d})"
                    )));
                }
                seen[d] = true;
                out.push(d);
            }
            out
        }
    };

    let spacings: Vec<f64> = match spacing {
        None => vec![1.0; resolved_dims.len()],
        Some(sp) => {
            if sp.len() == 1 {
                vec![sp[0]; resolved_dims.len()]
            } else if sp.len() == resolved_dims.len() {
                sp.to_vec()
            } else {
                return Err(FireError::InvalidArgument(format!(
                    "gradient(): spacing length ({}) must be 1 or match dims length ({})",
                    sp.len(),
                    resolved_dims.len()
                )));
            }
        }
    };

    let min_len = edge_order + 1;
    let mut outputs = Vec::with_capacity(resolved_dims.len());

    for (&d, &h) in resolved_dims.iter().zip(&spacings) {
        let n = input.dims()[d];
        if n < min_len {
            return Err(FireError::InvalidArgument(format!(
                "gradient(): dimension {d} has size {n}, which is smaller than edge_order + 1 ({min_len})"
            )));
        }

        let d_i = d as isize;
        let two_h_t = scalar_const_f64_like(2.0 * h, input)?;

        let (left, right) = if edge_order == 1 {
            let h_t = scalar_const_f64_like(h, input)?;
            let l = input
                .narrow(d_i, 1, 1)?
                .sub(&input.narrow(d_i, 0, 1)?)?
                .div(&h_t)?;
            let r = input
                .narrow(d_i, n - 1, 1)?
                .sub(&input.narrow(d_i, n - 2, 1)?)?
                .div(&h_t)?;
            (l, r)
        } else {
            let c_neg3 = scalar_const_f64_like(-3.0, input)?;
            let c_3 = scalar_const_f64_like(3.0, input)?;
            let c_4 = scalar_const_f64_like(4.0, input)?;
            let l = input
                .narrow(d_i, 0, 1)?
                .mul(&c_neg3)?
                .add(&input.narrow(d_i, 1, 1)?.mul(&c_4)?)?
                .sub(&input.narrow(d_i, 2, 1)?)?
                .div(&two_h_t)?;
            let r = input
                .narrow(d_i, n - 1, 1)?
                .mul(&c_3)?
                .sub(&input.narrow(d_i, n - 2, 1)?.mul(&c_4)?)?
                .add(&input.narrow(d_i, n - 3, 1)?)?
                .div(&two_h_t)?;
            (l, r)
        };

        let grad_d = if n == 2 {
            cat_differentiable(&[&left, &right], d_i)?
        } else {
            let mid = input
                .narrow(d_i, 2, n - 2)?
                .sub(&input.narrow(d_i, 0, n - 2)?)?
                .div(&two_h_t)?;
            cat_differentiable(&[&left, &mid, &right], d_i)?
        };
        outputs.push(grad_d);
    }

    Ok(outputs)
}

/// Computes a multidimensional histogram `(hist, bin_edges)` over sample coordinates of shape
/// `[..., D]` (flattening leading dimensions to `[N, D]`), matching `torch.histogramdd`.
///
/// Bin intervals are half-open `[edge[k], edge[k + 1])` for `k < b - 1` and closed
/// `[edge[b - 1], edge[b]]` on the final bin. When `density == true`, each bin count is divided by
/// `total_in_range * bin_volume`.
pub fn histogramdd(
    input: &Tensor,
    bins: &[usize],
    range: Option<&[(f64, f64)]>,
    density: bool,
) -> FireResult<(Tensor, Vec<Tensor>)> {
    validate_float_dtype("histogramdd", input)?;
    let rank = input.rank();
    if rank < 2 {
        return Err(FireError::ShapeMismatch(format!(
            "histogramdd(): input must have at least 2 dimensions [..., D], got shape {}",
            input.shape()
        )));
    }
    let dims = input.dims();
    let d_count = dims[rank - 1];
    if d_count == 0 {
        return Err(FireError::InvalidArgument(
            "histogramdd(): coordinate dimension D must be >= 1".into(),
        ));
    }
    if bins.len() != d_count {
        return Err(FireError::InvalidArgument(format!(
            "histogramdd(): bins length ({}) must match input last dimension ({d_count})",
            bins.len()
        )));
    }
    let mut total_bins = 1usize;
    for (ax, &b) in bins.iter().enumerate() {
        if b == 0 {
            return Err(FireError::InvalidArgument(format!(
                "histogramdd(): bins[{ax}] must be >= 1, got 0"
            )));
        }
        total_bins = total_bins.checked_mul(b).ok_or_else(|| {
            FireError::InvalidArgument("histogramdd(): total bin count overflow".into())
        })?;
    }
    if let Some(rng) = range {
        if rng.len() != d_count {
            return Err(FireError::InvalidArgument(format!(
                "histogramdd(): range length ({}) must match input last dimension ({d_count})",
                rng.len()
            )));
        }
        for (ax, &(lo, hi)) in rng.iter().enumerate() {
            if !lo.is_finite() || !hi.is_finite() {
                return Err(FireError::InvalidArgument(format!(
                    "histogramdd(): range[{ax}] = ({lo}, {hi}) must be finite"
                )));
            }
            if lo > hi {
                return Err(FireError::InvalidArgument(format!(
                    "histogramdd(): range[{ax}] lower bound {lo} exceeds upper bound {hi}"
                )));
            }
        }
    }

    let dtype = input.dtype();
    let device = input.device();
    let n_samples: usize = dims[..rank - 1].iter().try_fold(1usize, |acc, &sz| {
        acc.checked_mul(sz).ok_or_else(|| {
            FireError::InvalidArgument("histogramdd(): sample count overflow".into())
        })
    })?;

    if device == Device::Meta {
        let hist = Tensor::zeros(bins, dtype, Device::Meta)?;
        let mut edges = Vec::with_capacity(d_count);
        for &b in bins {
            edges.push(Tensor::zeros(&[b + 1], dtype, Device::Meta)?);
        }
        return Ok((hist, edges));
    }

    let mut bin_strides = vec![1usize; d_count];
    for ax in (0..d_count.saturating_sub(1)).rev() {
        bin_strides[ax] = bin_strides[ax + 1] * bins[ax + 1];
    }

    // Native zero-fallback OpenCL iGPU path when explicit ranges are provided on F32.
    if device == Device::Igpu
        && dtype == DType::F32
        && n_samples > 0
        && total_bins <= 8_388_607
        && range.is_some()
    {
        if let Some(rng) = range {
            return no_grad(|| -> FireResult<(Tensor, Vec<Tensor>)> {
                let flat_x = input.reshape(&[n_samples, d_count])?;
                let mut edges_tensors = Vec::with_capacity(d_count);
                let mut flat_bin_f = Tensor::zeros(&[n_samples], DType::F32, device)?;
                let mut in_range = Tensor::full_with_dtype(&[n_samples], 1.0, DType::Bool, device)?;

                for ax in 0..d_count {
                    let b = bins[ax];
                    let (mut lo, mut hi) = rng[ax];
                    if lo == hi {
                        lo -= 0.5;
                        hi += 0.5;
                    }
                    let edges_d = Tensor::linspace(lo, hi, b + 1, dtype, device)?;
                    let col = flat_x.select(1, ax as isize)?;
                    let lo_f = f64::from(lo as f32);
                    let hi_f = f64::from(hi as f32);
                    let in_ax = col.ge_scalar(lo_f)?.logical_and(&col.le_scalar(hi_f)?)?;
                    in_range = in_range.logical_and(&in_ax)?;

                    // `right = true` (upper_bound): first edge strictly greater than `col`.
                    let pos_i32 = edges_d.searchsorted(&col, true, true)?;
                    let pos_f = pos_i32.to_dtype(DType::F32)?;
                    let one_f = Tensor::full_with_dtype(&[], 1.0, DType::F32, device)?;
                    let bin_k = pos_f.sub(&one_f)?.clamp(Some(0.0), Some((b - 1) as f64))?;
                    let stride_f =
                        Tensor::full_with_dtype(&[], bin_strides[ax] as f64, DType::F32, device)?;
                    flat_bin_f = flat_bin_f.add(&bin_k.mul(&stride_f)?)?;
                    edges_tensors.push(edges_d);
                }

                let zeros_n = Tensor::zeros(&[n_samples], DType::F32, device)?;
                let ones_n = Tensor::ones(&[n_samples], DType::F32, device)?;
                let safe_idx =
                    Tensor::where_cond(&in_range, &flat_bin_f, &zeros_n)?.to_dtype(DType::I32)?;
                let weights = Tensor::where_cond(&in_range, &ones_n, &zeros_n)?;

                let counts_flat = Tensor::zeros(&[total_bins], DType::F32, device)?
                    .scatter_add(0, &safe_idx, &weights)?;
                let mut hist = counts_flat.reshape(bins)?;

                if density {
                    let total_t = weights.sum_dims(&[], false)?;
                    let mut vol = Tensor::ones(bins, DType::F32, device)?;
                    for ax in 0..d_count {
                        let b = bins[ax];
                        let ed = &edges_tensors[ax];
                        let w = ed.narrow(0, 1, b)?.sub(&ed.narrow(0, 0, b)?)?;
                        let mut view_shape = vec![1usize; d_count];
                        view_shape[ax] = b;
                        vol = vol.mul(&w.reshape(&view_shape)?)?;
                    }
                    hist = hist.div(&vol.mul(&total_t)?)?;
                }
                Ok((hist, edges_tensors))
            });
        }
    }

    crate::record_host_fallback(device);
    let data = if n_samples == 0 {
        Vec::new()
    } else {
        input.to_f64_vec()?
    };

    let mut bounds: Vec<(f64, f64)> = Vec::with_capacity(d_count);
    for ax in 0..d_count {
        let (mut lo, mut hi) = if let Some(rng) = range {
            rng[ax]
        } else if n_samples == 0 {
            (0.0, 1.0)
        } else {
            let mut min_v = f64::INFINITY;
            let mut max_v = f64::NEG_INFINITY;
            for i in 0..n_samples {
                let v = data[i * d_count + ax];
                if !v.is_finite() {
                    return Err(FireError::InvalidArgument(format!(
                        "histogramdd(): non-finite value encountered along dim {ax} without explicit range"
                    )));
                }
                if v < min_v {
                    min_v = v;
                }
                if v > max_v {
                    max_v = v;
                }
            }
            (min_v, max_v)
        };
        if lo == hi {
            lo -= 0.5;
            hi += 0.5;
        }
        bounds.push((lo, hi));
    }

    let quantize = |v: f64| -> f64 {
        match dtype {
            DType::F32 => f64::from(v as f32),
            DType::F16 => f64::from(DType::f16_bits_to_f32(DType::f32_to_f16_bits(v as f32))),
            DType::BF16 => f64::from(DType::bf16_bits_to_f32(DType::f32_to_bf16_bits(v as f32))),
            DType::F8E4M3Fn => f64::from(DType::f8e4m3fn_bits_to_f32(DType::f32_to_f8e4m3fn_bits(
                v as f32,
            ))),
            DType::F8E5M2 => f64::from(DType::f8e5m2_bits_to_f32(DType::f32_to_f8e5m2_bits(
                v as f32,
            ))),
            _ => v,
        }
    };

    let mut edge_vecs: Vec<Vec<f64>> = Vec::with_capacity(d_count);
    let mut edges_tensors: Vec<Tensor> = Vec::with_capacity(d_count);
    for (ax, &b) in bins.iter().enumerate() {
        let (lo, hi) = bounds[ax];
        let denom = b as f64;
        let mut ev = Vec::with_capacity(b + 1);
        for k in 0..=b {
            let raw = if k == b {
                hi
            } else {
                lo + (hi - lo) * (k as f64) / denom
            };
            ev.push(quantize(raw));
        }
        edges_tensors.push(Tensor::linspace(lo, hi, b + 1, dtype, device)?);
        edge_vecs.push(ev);
    }

    let mut counts = vec![0.0f64; total_bins];
    let mut total_in_range = 0.0f64;
    for i in 0..n_samples {
        let mut flat_bin = 0usize;
        let mut valid = true;
        for ax in 0..d_count {
            let v = data[i * d_count + ax];
            let edges = &edge_vecs[ax];
            let b = bins[ax];
            let lo = edges[0];
            let hi = edges[b];
            if !v.is_finite() || v < lo || v > hi {
                valid = false;
                break;
            }
            let k = if v == hi {
                b - 1
            } else {
                let pos = edges.partition_point(|&e| e <= v);
                pos.saturating_sub(1).min(b - 1)
            };
            flat_bin += k * bin_strides[ax];
        }
        if valid {
            counts[flat_bin] += 1.0;
            total_in_range += 1.0;
        }
    }

    if density {
        for (flat_idx, slot) in counts.iter_mut().enumerate() {
            let mut rem = flat_idx;
            let mut vol = 1.0f64;
            for ax in 0..d_count {
                let k = rem / bin_strides[ax];
                rem %= bin_strides[ax];
                vol *= edge_vecs[ax][k + 1] - edge_vecs[ax][k];
            }
            *slot /= total_in_range * vol;
        }
    }

    let mut hist_bytes = Vec::with_capacity(checked_byte_len(total_bins, dtype)?);
    for &c in &counts {
        let (pat, width) = encode_scalar(c, dtype);
        hist_bytes.extend_from_slice(&pat[..width]);
    }
    let hist = Tensor::from_bytes(&hist_bytes, bins, dtype, device)?;
    Ok((hist, edges_tensors))
}

impl Tensor {
    /// Generates all length-`r` lexicographic combinations of a 1-D tensor (see [`combinations`]).
    pub fn combinations(&self, r: usize, with_replacement: bool) -> FireResult<Self> {
        combinations(self, r, with_replacement)
    }

    /// Estimates numerical partial derivatives along `dims` (see [`gradient`]).
    pub fn gradient(
        &self,
        spacing: Option<&[f64]>,
        dims: Option<&[isize]>,
        edge_order: usize,
    ) -> FireResult<Vec<Self>> {
        gradient(self, spacing, dims, edge_order)
    }

    /// Computes a multidimensional histogram `(hist, bin_edges)` (see [`histogramdd`]).
    pub fn histogramdd(
        &self,
        bins: &[usize],
        range: Option<&[(f64, f64)]>,
        density: bool,
    ) -> FireResult<(Self, Vec<Self>)> {
        histogramdd(self, bins, range, density)
    }
}
