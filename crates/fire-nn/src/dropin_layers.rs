//! Wave 11 Group 26B `nn` functional helpers, activation/pooling/loss `Module` wrappers,
//! `ParameterList`/`ParameterDict`, `Lazy*` thread-safe deferred-init modules, 1D/2D/3D padding
//! layers, `LPPool*`, `FractionalMaxPool*`, `MaxUnpool*`, and margin losses matching PyTorch 2.14.1.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::{Arc, Mutex};

pub use fire_backend::ReductionMode;
use fire_backend::{CrossEntropyOpts, PadMode};
use fire_tensor::custom_fn::apply_custom_function;
use fire_tensor::{no_grad, CompareOp, Tensor};
use fire_types::{with_default_generator, DType, Device, FireError, FireResult, Generator};

use crate::conv_norm::{BatchNorm2d, Conv1d, Conv2d};
use crate::linear::Linear;
use crate::losses_act_layers::{NLLLoss, Reduction};
use crate::module::{convert_tensor, Module};
use crate::spatial_layers::{BatchNorm1d, Conv3d};
use crate::vision_metric_layers::BatchNorm3d;

/// Exact PyTorch SELU alpha-dropout saturation constant (`-SELU_ALPHA * SELU_SCALE`).
const ALPHA_DROPOUT_PRIME: f64 = -1.758_099_340_847_376_6;

// ============================================================================
// Internal Shared Validation & Tensor Helpers
// ============================================================================

fn validate_float_single(op: &str, x: &Tensor) -> FireResult<()> {
    if !x.dtype().is_floating_point() {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: expected floating-point dtype, got {}",
            x.dtype()
        )));
    }
    Ok(())
}

fn validate_float_pair(op: &str, a: &Tensor, b: &Tensor) -> FireResult<()> {
    if a.device() != b.device() {
        return Err(FireError::DeviceMismatch(format!(
            "{op}: device mismatch ({} vs {})",
            a.device(),
            b.device()
        )));
    }
    if a.dtype() != b.dtype() {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: dtype mismatch ({} vs {})",
            a.dtype(),
            b.dtype()
        )));
    }
    if !a.dtype().is_floating_point() {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: expected floating-point dtype, got {}",
            a.dtype()
        )));
    }
    Ok(())
}

fn scalar_like(val: f64, like: &Tensor) -> FireResult<Tensor> {
    let shape: &[usize] = if like.rank() == 0 { &[] } else { &[1] };
    Tensor::full_with_dtype(shape, val, like.dtype(), like.device())
}

fn f64_vec_to_tensor(
    vals: &[f64],
    shape: &[usize],
    dtype: DType,
    device: Device,
) -> FireResult<Tensor> {
    let t = Tensor::from_f64(vals, shape, device)?;
    if dtype == DType::F64 {
        Ok(t)
    } else {
        t.to_dtype(dtype)
    }
}

fn apply_reduction_mode(elem: &Tensor, reduction: ReductionMode) -> FireResult<Tensor> {
    match reduction {
        ReductionMode::None => Ok(elem.clone()),
        ReductionMode::Sum => elem.sum_dims(&[], false),
        ReductionMode::Mean => elem.mean_dims(&[], false),
    }
}

fn to_isize_checked(op: &str, v: usize) -> FireResult<isize> {
    isize::try_from(v)
        .map_err(|_| FireError::InvalidArgument(format!("{op}: padding {v} exceeds isize::MAX")))
}

fn with_rng<R, F>(gen: Option<&mut Generator>, f: F) -> FireResult<R>
where
    F: FnOnce(&mut Generator) -> FireResult<R>,
{
    match gen {
        Some(g) => f(g),
        None => with_default_generator(f),
    }
}

#[inline]
fn next_uniform_f64(rng: &mut Generator, low: f64, high: f64) -> f64 {
    let u = ((rng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    low + u * (high - low)
}

fn validate_dropout_p(op: &str, p: f64) -> FireResult<()> {
    if !p.is_finite() || !(0.0..=1.0).contains(&p) {
        return Err(FireError::InvalidArgument(format!(
            "{op}: dropout probability p must be in [0.0, 1.0], got {p}"
        )));
    }
    Ok(())
}

/// Computes `x^norm_type` matching PyTorch `input.pow(norm_type)` inside `F.lp_pool{1,2,3}d`:
/// signed for odd integer exponents, positive for even integer exponents, and `NaN` for
/// negative bases with fractional exponents.
fn lp_pool_input_pow(x: &Tensor, norm_type: f64) -> FireResult<Tensor> {
    if norm_type == 1.0 {
        Ok(x.clone())
    } else if norm_type == 2.0 {
        x.mul(x)
    } else {
        x.pow_scalar(norm_type)
    }
}

/// Computes `(vol * avg)^(1 / norm_type)` matching PyTorch `F.lp_pool{1,2,3}d`:
/// masks exact zeros to `0.0` with zero gradient (avoiding `0^(1/p - 1)` singularities and
/// matching PyTorch's zero-sum zero-gradient contract), preserves negative sums for `p == 1.0`,
/// and propagates `NaN` for negative sums with fractional `1 / norm_type`.
fn safe_lp_root(avg: &Tensor, kernel_volume: f64, norm_type: f64) -> FireResult<Tensor> {
    let sum_p = avg.mul(&scalar_like(kernel_volume, avg)?)?;
    let is_zero = sum_p.eq_scalar(0.0)?;
    let zero = scalar_like(0.0, &sum_p)?;
    if norm_type == 1.0 {
        return Tensor::where_cond(&is_zero, &zero, &sum_p);
    }
    let one = scalar_like(1.0, &sum_p)?;
    let safe_base = Tensor::where_cond(&is_zero, &one, &sum_p)?;
    let powered = if norm_type == 2.0 {
        safe_base.sqrt()?
    } else {
        safe_base.pow_scalar(1.0 / norm_type)?
    };
    Tensor::where_cond(&is_zero, &zero, &powered)
}

/// Exact PyTorch `ATen/native/FractionalMaxPool{2,3}d.cpp` `generate_intervals`.
fn generate_fractional_intervals(
    sample: f64,
    input_size: usize,
    output_size: usize,
    pool_size: usize,
) -> Vec<usize> {
    let mut seq = vec![0usize; output_size];
    if output_size > 1 {
        let alpha = (input_size - pool_size) as f64 / (output_size - 1) as f64;
        let offset = (sample * alpha) as isize;
        for (i, slot) in seq.iter_mut().enumerate().take(output_size - 1) {
            let v = (((i as f64 + sample) * alpha) as isize) - offset;
            *slot = v.clamp(0, (input_size - pool_size) as isize) as usize;
        }
    }
    if let Some(last) = seq.last_mut() {
        *last = input_size - pool_size;
    }
    seq
}

fn compute_max_unpool_dim(
    op: &str,
    in_len: usize,
    kernel: usize,
    stride: usize,
    padding: usize,
    output_size: Option<usize>,
) -> FireResult<usize> {
    if in_len == 0 {
        return Ok(output_size.unwrap_or(0));
    }
    let default_i =
        (in_len as isize - 1) * (stride as isize) - 2 * (padding as isize) + (kernel as isize);
    if let Some(os) = output_size {
        if os == 0 {
            return Err(FireError::InvalidArgument(format!(
                "{op}: output_size must be > 0, got 0"
            )));
        }
        let min_sz = default_i - (stride as isize);
        let max_sz = default_i + (stride as isize);
        let os_i = os as isize;
        if os_i <= min_sz || os_i >= max_sz {
            return Err(FireError::InvalidArgument(format!(
                "{op}: requested output_size {os} is outside valid range ({min_sz}, {max_sz}) for default {default_i}"
            )));
        }
        Ok(os)
    } else {
        if default_i <= 0 {
            return Err(FireError::InvalidArgument(format!(
                "{op}: computed non-positive output size {default_i}"
            )));
        }
        Ok(default_i as usize)
    }
}

fn channel_dropout_fn(
    op: &str,
    spatial_dims: usize,
    x: &Tensor,
    p: f64,
    training: bool,
    gen: Option<&mut Generator>,
) -> FireResult<Tensor> {
    validate_float_single(op, x)?;
    validate_dropout_p(op, p)?;
    let rank = x.rank();
    let min_rank = spatial_dims + 1;
    let max_rank = spatial_dims + 2;
    if rank < min_rank || rank > max_rank {
        return Err(FireError::ShapeMismatch(format!(
            "{op} expects {min_rank}D or {max_rank}D input, got {}",
            x.shape()
        )));
    }
    if !training || p == 0.0 || x.numel() == 0 {
        return Ok(x.clone());
    }
    if p == 1.0 {
        let zeros = Tensor::zeros_like(x)?;
        return x.mul(&zeros);
    }

    let prefix_len = rank - spatial_dims;
    let mut mask_shape = Vec::with_capacity(rank);
    mask_shape.extend_from_slice(&x.dims()[..prefix_len]);
    mask_shape.resize(rank, 1);

    if x.device() == Device::Meta {
        let mask = Tensor::zeros(&mask_shape, x.dtype(), Device::Meta)?;
        return x.mul(&mask);
    }

    let num_channels: usize = x.dims()[..prefix_len].iter().copied().product();
    let scale = 1.0 / (1.0 - p);
    let mask_vals = with_rng(gen, |rng| {
        let mut vals = Vec::with_capacity(num_channels);
        for _ in 0..num_channels {
            vals.push(if next_uniform_f64(rng, 0.0, 1.0) >= p {
                scale
            } else {
                0.0
            });
        }
        Ok(vals)
    })?;

    let mask = no_grad(|| f64_vec_to_tensor(&mask_vals, &mask_shape, x.dtype(), x.device()))?;
    x.mul(&mask)
}

// ============================================================================
// PART 1: Differentiable Functional Helpers
// ============================================================================

/// Elementwise ReLU6: `clamp(x, 0, 6)`, matching `torch.nn.functional.relu6`.
pub fn relu6(x: &Tensor) -> FireResult<Tensor> {
    validate_float_single("relu6", x)?;
    x.clamp(Some(0.0), Some(6.0))
}

/// Randomized Leaky ReLU matching `torch.nn.functional.rrelu`.
///
/// During training, negative entries are scaled by per-element uniform noise in `[lower, upper)`.
/// During evaluation (`training == false`), uses the deterministic midpoint slope `(lower + upper) / 2`.
pub fn rrelu(
    x: &Tensor,
    lower: f64,
    upper: f64,
    training: bool,
    gen: Option<&mut Generator>,
) -> FireResult<Tensor> {
    validate_float_single("rrelu", x)?;
    if !lower.is_finite() || !upper.is_finite() || lower > upper {
        return Err(FireError::InvalidArgument(format!(
            "rrelu requires finite lower <= upper, got lower={lower}, upper={upper}"
        )));
    }
    let mid = 0.5 * (lower + upper);
    if !training || x.numel() == 0 || x.device() == Device::Meta || lower == upper {
        return x.leaky_relu(mid);
    }

    let numel = x.numel();
    let noise_vals = with_rng(gen, |rng| {
        let mut vals = Vec::with_capacity(numel);
        for _ in 0..numel {
            vals.push(next_uniform_f64(rng, lower, upper));
        }
        Ok(vals)
    })?;
    let noise = no_grad(|| f64_vec_to_tensor(&noise_vals, x.dims(), x.dtype(), x.device()))?;
    Tensor::where_cond(&x.gt_scalar(0.0)?, x, &x.mul(&noise)?)
}

/// Hard shrinkage (`0` if `|x| <= lambd`, else `x`), matching `torch.nn.functional.hardshrink`.
pub fn hardshrink(x: &Tensor, lambd: f64) -> FireResult<Tensor> {
    validate_float_single("hardshrink", x)?;
    if !lambd.is_finite() || lambd < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "hardshrink requires finite lambd >= 0, got {lambd}"
        )));
    }
    let keep = x.abs()?.gt_scalar(lambd)?;
    let zero = Tensor::zeros_like(x)?;
    Tensor::where_cond(&keep, x, &zero)
}

/// Soft shrinkage (`x - lambd` if `x > lambd`, `x + lambd` if `x < -lambd`, else `0`),
/// matching `torch.nn.functional.softshrink`.
pub fn softshrink(x: &Tensor, lambd: f64) -> FireResult<Tensor> {
    validate_float_single("softshrink", x)?;
    if !lambd.is_finite() || lambd < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "softshrink requires finite lambd >= 0, got {lambd}"
        )));
    }
    let lam = scalar_like(lambd, x)?;
    let zero = Tensor::zeros_like(x)?;
    let pos = x.gt_scalar(lambd)?;
    let neg = x.lt_scalar(-lambd)?;
    let pos_branch = x.sub(&lam)?;
    let neg_branch = x.add(&lam)?;
    let neg_or_zero = Tensor::where_cond(&neg, &neg_branch, &zero)?;
    Tensor::where_cond(&pos, &pos_branch, &neg_or_zero)
}

/// Tanh shrinkage (`x - tanh(x)`), matching `torch.nn.functional.tanhshrink`.
pub fn tanhshrink(x: &Tensor) -> FireResult<Tensor> {
    validate_float_single("tanhshrink", x)?;
    x.sub(&x.tanh()?)
}

/// Elementwise threshold (`x` if `x > threshold`, else `value`), matching `torch.nn.functional.threshold`.
pub fn threshold(x: &Tensor, threshold: f64, value: f64) -> FireResult<Tensor> {
    validate_float_single("threshold", x)?;
    if !threshold.is_finite() || !value.is_finite() {
        return Err(FireError::InvalidArgument(format!(
            "threshold requires finite threshold ({threshold}) and value ({value})"
        )));
    }
    let mask = x.gt_scalar(threshold)?;
    let val = Tensor::full_like(x, value)?;
    Tensor::where_cond(&mask, x, &val)
}

/// Softmin along `dim`: `softmax(-x, dim)`, matching `torch.nn.functional.softmin`.
pub fn softmin(x: &Tensor, dim: isize) -> FireResult<Tensor> {
    validate_float_single("softmin", x)?;
    x.neg()?.softmax(dim)
}

/// 1D channel dropout (`[C, L]` or `[N, C, L]`), matching `torch.nn.functional.dropout1d`.
pub fn dropout1d(
    x: &Tensor,
    p: f64,
    training: bool,
    gen: Option<&mut Generator>,
) -> FireResult<Tensor> {
    channel_dropout_fn("dropout1d", 1, x, p, training, gen)
}

/// 2D spatial feature-map dropout (`[C, H, W]` or `[N, C, H, W]`), matching `torch.nn.functional.dropout2d`.
pub fn dropout2d(
    x: &Tensor,
    p: f64,
    training: bool,
    gen: Option<&mut Generator>,
) -> FireResult<Tensor> {
    channel_dropout_fn("dropout2d", 2, x, p, training, gen)
}

/// 3D volumetric feature-map dropout (`[C, D, H, W]` or `[N, C, D, H, W]`), matching `torch.nn.functional.dropout3d`.
pub fn dropout3d(
    x: &Tensor,
    p: f64,
    training: bool,
    gen: Option<&mut Generator>,
) -> FireResult<Tensor> {
    channel_dropout_fn("dropout3d", 3, x, p, training, gen)
}

/// Self-normalizing SELU alpha dropout matching `torch.nn.functional.alpha_dropout`.
pub fn alpha_dropout(
    x: &Tensor,
    p: f64,
    training: bool,
    gen: Option<&mut Generator>,
) -> FireResult<Tensor> {
    validate_float_single("alpha_dropout", x)?;
    validate_dropout_p("alpha_dropout", p)?;
    if !training || p == 0.0 || x.numel() == 0 {
        return Ok(x.clone());
    }
    if p == 1.0 {
        let zeros = Tensor::zeros_like(x)?;
        return x.mul(&zeros);
    }
    if x.device() == Device::Meta {
        let mask = Tensor::zeros_like(x)?;
        return x.mul(&mask);
    }

    let keep_prob = 1.0 - p;
    let a = (keep_prob * (1.0 + p * ALPHA_DROPOUT_PRIME * ALPHA_DROPOUT_PRIME)).powf(-0.5);
    let b = -a * ALPHA_DROPOUT_PRIME * p;
    let drop_shift = a * ALPHA_DROPOUT_PRIME + b;

    let numel = x.numel();
    let (scale_vals, shift_vals) = with_rng(gen, |rng| {
        let mut sv = Vec::with_capacity(numel);
        let mut bv = Vec::with_capacity(numel);
        for _ in 0..numel {
            if next_uniform_f64(rng, 0.0, 1.0) >= p {
                sv.push(a);
                bv.push(b);
            } else {
                sv.push(0.0);
                bv.push(drop_shift);
            }
        }
        Ok((sv, bv))
    })?;

    let (scale_t, shift_t) = no_grad(|| -> FireResult<(Tensor, Tensor)> {
        Ok((
            f64_vec_to_tensor(&scale_vals, x.dims(), x.dtype(), x.device())?,
            f64_vec_to_tensor(&shift_vals, x.dims(), x.dtype(), x.device())?,
        ))
    })?;
    x.mul(&scale_t)?.add(&shift_t)
}

/// Differentiable `L_p` normalization `x / max(||x||_p, eps)` along `dim`,
/// matching `torch.nn.functional.normalize`.
pub fn normalize_lp(x: &Tensor, p: f64, dim: isize, eps: f64) -> FireResult<Tensor> {
    validate_float_single("normalize_lp", x)?;
    if p.is_nan() {
        return Err(FireError::InvalidArgument(
            "normalize_lp: p must not be NaN".into(),
        ));
    }
    if !eps.is_finite() || eps < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "normalize_lp: eps must be finite and >= 0, got {eps}"
        )));
    }
    let _ = x.shape().resolve_dim(dim)?;
    let norm = x.vector_norm(p, &[dim], true)?;
    let denom = norm.clamp(Some(eps), None)?;
    x.div(&denom)
}

/// Differentiable 1D `L_p` pooling `(kernel_size * avg_pool1d(x^p))^{1/p}` over sliding windows
/// of `[C, L]` or `[N, C, L]`, matching `torch.nn.functional.lp_pool1d`.
pub fn lp_pool1d(
    x: &Tensor,
    norm_type: f64,
    kernel_size: usize,
    stride: Option<usize>,
    ceil_mode: bool,
) -> FireResult<Tensor> {
    validate_float_single("lp_pool1d", x)?;
    if x.rank() != 2 && x.rank() != 3 {
        return Err(FireError::ShapeMismatch(format!(
            "lp_pool1d expects 2D [C, L] or 3D [N, C, L] input, got {}",
            x.shape()
        )));
    }
    let s = stride.unwrap_or(kernel_size);
    if kernel_size == 0 || s == 0 {
        return Err(FireError::InvalidArgument(format!(
            "lp_pool1d requires kernel_size > 0 and stride > 0, got k={kernel_size}, s={s}"
        )));
    }
    if norm_type.is_nan() || norm_type <= 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "lp_pool1d requires norm_type > 0, got {norm_type}"
        )));
    }
    if norm_type == f64::INFINITY {
        return x.abs()?.max_pool1d(kernel_size, Some(s), 0, 1, ceil_mode);
    }

    let powered = lp_pool_input_pow(x, norm_type)?;
    let avg = powered.avg_pool1d(kernel_size, Some(s), 0, ceil_mode, true)?;
    safe_lp_root(&avg, kernel_size as f64, norm_type)
}

/// Differentiable 2D `L_p` pooling `(k_h * k_w * avg_pool2d(x^p))^{1/p}` over sliding windows
/// of `[C, H, W]` or `[N, C, H, W]`, matching `torch.nn.functional.lp_pool2d`.
pub fn lp_pool2d(
    x: &Tensor,
    norm_type: f64,
    kernel_size: [usize; 2],
    stride: Option<[usize; 2]>,
    ceil_mode: bool,
) -> FireResult<Tensor> {
    validate_float_single("lp_pool2d", x)?;
    let unbatched = match x.rank() {
        3 => true,
        4 => false,
        _ => {
            return Err(FireError::ShapeMismatch(format!(
                "lp_pool2d expects 3D [C, H, W] or 4D [N, C, H, W] input, got {}",
                x.shape()
            )));
        }
    };
    let s = stride.unwrap_or(kernel_size);
    if kernel_size.contains(&0) || s.contains(&0) {
        return Err(FireError::InvalidArgument(format!(
            "lp_pool2d requires kernel_size > 0 and stride > 0, got k={kernel_size:?}, s={s:?}"
        )));
    }
    if norm_type.is_nan() || norm_type <= 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "lp_pool2d requires norm_type > 0, got {norm_type}"
        )));
    }

    let x4 = if unbatched {
        x.unsqueeze(0)?
    } else {
        x.clone()
    };
    let out4 = if norm_type == f64::INFINITY {
        x4.abs()?
            .unsqueeze(2)?
            .max_pool3d(
                [1, kernel_size[0], kernel_size[1]],
                Some([1, s[0], s[1]]),
                [0, 0, 0],
                [1, 1, 1],
                ceil_mode,
            )?
            .squeeze_dim(2)?
    } else {
        let powered = lp_pool_input_pow(&x4, norm_type)?;
        let avg = powered
            .unsqueeze(2)?
            .avg_pool3d(
                [1, kernel_size[0], kernel_size[1]],
                Some([1, s[0], s[1]]),
                [0, 0, 0],
                ceil_mode,
                true,
            )?
            .squeeze_dim(2)?;
        let area = (kernel_size[0] * kernel_size[1]) as f64;
        safe_lp_root(&avg, area, norm_type)?
    };
    if unbatched {
        out4.squeeze_dim(0)
    } else {
        Ok(out4)
    }
}

/// Differentiable 3D `L_p` pooling `(k_d * k_h * k_w * avg_pool3d(x^p))^{1/p}` over sliding windows
/// of `[C, D, H, W]` or `[N, C, D, H, W]`, matching `torch.nn.functional.lp_pool3d`.
pub fn lp_pool3d(
    x: &Tensor,
    norm_type: f64,
    kernel_size: [usize; 3],
    stride: Option<[usize; 3]>,
    ceil_mode: bool,
) -> FireResult<Tensor> {
    validate_float_single("lp_pool3d", x)?;
    if x.rank() != 4 && x.rank() != 5 {
        return Err(FireError::ShapeMismatch(format!(
            "lp_pool3d expects 4D [C, D, H, W] or 5D [N, C, D, H, W] input, got {}",
            x.shape()
        )));
    }
    let s = stride.unwrap_or(kernel_size);
    if kernel_size.contains(&0) || s.contains(&0) {
        return Err(FireError::InvalidArgument(format!(
            "lp_pool3d requires kernel_size > 0 and stride > 0, got k={kernel_size:?}, s={s:?}"
        )));
    }
    if norm_type.is_nan() || norm_type <= 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "lp_pool3d requires norm_type > 0, got {norm_type}"
        )));
    }
    if norm_type == f64::INFINITY {
        return x
            .abs()?
            .max_pool3d(kernel_size, Some(s), [0, 0, 0], [1, 1, 1], ceil_mode);
    }

    let powered = lp_pool_input_pow(x, norm_type)?;
    let avg = powered.avg_pool3d(kernel_size, Some(s), [0, 0, 0], ceil_mode, true)?;
    let volume = (kernel_size[0] * kernel_size[1] * kernel_size[2]) as f64;
    safe_lp_root(&avg, volume, norm_type)
}

fn extract_fractional_samples(
    op: &str,
    random_samples: Option<&Tensor>,
    unbatched: bool,
    n: usize,
    c: usize,
    ndim: usize,
    gen: Option<&mut Generator>,
) -> FireResult<Vec<f64>> {
    let planes = n * c;
    let needed = planes * ndim;
    if let Some(rs) = random_samples {
        validate_float_single(&format!("{op} random_samples"), rs)?;
        let expected_valid = if unbatched {
            rs.dims() == [c, ndim] || rs.dims() == [1, c, ndim]
        } else {
            rs.dims() == [n, c, ndim]
        };
        if !expected_valid {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: random_samples shape {} incompatible with (N={n}, C={c}, ndim={ndim})",
                rs.shape()
            )));
        }
        let vals = rs.to_f64_vec()?;
        for &u in &vals {
            if !u.is_finite() || !(0.0..1.0).contains(&u) {
                return Err(FireError::InvalidArgument(format!(
                    "{op}: random_samples values must be in [0.0, 1.0), got {u}"
                )));
            }
        }
        Ok(vals)
    } else {
        with_rng(gen, |rng| {
            let mut vals = Vec::with_capacity(needed);
            for _ in 0..needed {
                vals.push(next_uniform_f64(rng, 0.0, 1.0));
            }
            Ok(vals)
        })
    }
}

fn fractional_max_pool2d_with_gen(
    x: &Tensor,
    kernel_size: [usize; 2],
    output_size: [usize; 2],
    random_samples: Option<&Tensor>,
    gen: Option<&mut Generator>,
) -> FireResult<(Tensor, Tensor)> {
    validate_float_single("fractional_max_pool2d", x)?;
    let (unbatched, n, c, h_in, w_in) = match x.rank() {
        3 => (true, 1usize, x.dims()[0], x.dims()[1], x.dims()[2]),
        4 => (false, x.dims()[0], x.dims()[1], x.dims()[2], x.dims()[3]),
        _ => {
            return Err(FireError::ShapeMismatch(format!(
                "fractional_max_pool2d expects 3D [C, H, W] or 4D [N, C, H, W], got {}",
                x.shape()
            )));
        }
    };
    let (kh, kw) = (kernel_size[0], kernel_size[1]);
    let (h_out, w_out) = (output_size[0], output_size[1]);
    if kh == 0 || kw == 0 || h_out == 0 || w_out == 0 {
        return Err(FireError::InvalidArgument(format!(
            "fractional_max_pool2d requires positive kernel_size ({kernel_size:?}) and output_size ({output_size:?})"
        )));
    }
    if h_in < kh + h_out - 1 || w_in < kw + w_out - 1 {
        return Err(FireError::InvalidArgument(format!(
            "fractional_max_pool2d: output_size ({h_out}, {w_out}) + kernel_size ({kh}, {kw}) - 1 exceeds input ({h_in}, {w_in})"
        )));
    }

    let out_dims: Vec<usize> = if unbatched {
        vec![c, h_out, w_out]
    } else {
        vec![n, c, h_out, w_out]
    };
    if x.device() == Device::Meta || n == 0 || c == 0 {
        return Ok((
            Tensor::zeros(&out_dims, x.dtype(), x.device())?,
            Tensor::zeros(&out_dims, DType::I64, x.device())?,
        ));
    }

    let samples = extract_fractional_samples(
        "fractional_max_pool2d",
        random_samples,
        unbatched,
        n,
        c,
        2,
        gen,
    )?;
    let planes = n * c;
    let in_hw = h_in * w_in;
    let out_hw = h_out * w_out;
    let xd = x.to_f64_vec()?;
    let mut out_vals = vec![0.0f64; planes * out_hw];
    let mut idx_vals = vec![0i64; planes * out_hw];

    for p in 0..planes {
        let u_w = samples[p * 2];
        let u_h = samples[p * 2 + 1];
        let rows = generate_fractional_intervals(u_h, h_in, h_out, kh);
        let cols = generate_fractional_intervals(u_w, w_in, w_out, kw);
        let in_base = p * in_hw;
        let out_base = p * out_hw;

        for (oh, &h0) in rows.iter().enumerate() {
            for (ow, &w0) in cols.iter().enumerate() {
                let mut best_val = f64::NEG_INFINITY;
                let mut best_idx = (h0 * w_in + w0) as i64;
                let mut first = true;
                for ih in h0..(h0 + kh) {
                    let row_off = ih * w_in;
                    for iw in w0..(w0 + kw) {
                        let flat = row_off + iw;
                        let v = xd[in_base + flat];
                        if first || v > best_val || v.is_nan() {
                            best_val = v;
                            best_idx = flat as i64;
                            first = false;
                        }
                    }
                }
                let o_pos = out_base + oh * w_out + ow;
                out_vals[o_pos] = best_val;
                idx_vals[o_pos] = best_idx;
            }
        }
    }

    let out_raw = f64_vec_to_tensor(&out_vals, &out_dims, x.dtype(), x.device())?;
    let indices_t = Tensor::from_i64(&idx_vals, &out_dims, x.device())?;
    let in_dims = x.dims().to_vec();
    let in_numel = x.numel();

    let tracked = apply_custom_function(
        std::slice::from_ref(x),
        out_raw,
        std::slice::from_ref(&indices_t),
        move |saved, grad_out| {
            let idx = &saved[0];
            if grad_out.device() == Device::Meta || in_numel == 0 {
                return Ok(vec![Some(Tensor::zeros(
                    &in_dims,
                    grad_out.dtype(),
                    grad_out.device(),
                )?)]);
            }
            let go_flat = grad_out.contiguous()?.reshape(&[planes, out_hw])?;
            let idx_flat = idx.contiguous()?.reshape(&[planes, out_hw])?;
            let zeros = Tensor::zeros(&[planes, in_hw], grad_out.dtype(), grad_out.device())?;
            let grad_in = zeros
                .scatter_add(1, &idx_flat, &go_flat)?
                .reshape(&in_dims)?;
            Ok(vec![Some(grad_in)])
        },
    )?;
    Ok((tracked, indices_t))
}

/// 2D fractional max pooling returning `(output, indices)` with exact PyTorch pseudorandom
/// grid intervals and scatter-add backward, matching `torch.nn.functional.fractional_max_pool2d`.
pub fn fractional_max_pool2d(
    x: &Tensor,
    kernel_size: [usize; 2],
    output_size: [usize; 2],
    random_samples: Option<&Tensor>,
) -> FireResult<(Tensor, Tensor)> {
    fractional_max_pool2d_with_gen(x, kernel_size, output_size, random_samples, None)
}

fn fractional_max_pool3d_with_gen(
    x: &Tensor,
    kernel_size: [usize; 3],
    output_size: [usize; 3],
    random_samples: Option<&Tensor>,
    gen: Option<&mut Generator>,
) -> FireResult<(Tensor, Tensor)> {
    validate_float_single("fractional_max_pool3d", x)?;
    let (unbatched, n, c, d_in, h_in, w_in) = match x.rank() {
        4 => (
            true,
            1usize,
            x.dims()[0],
            x.dims()[1],
            x.dims()[2],
            x.dims()[3],
        ),
        5 => (
            false,
            x.dims()[0],
            x.dims()[1],
            x.dims()[2],
            x.dims()[3],
            x.dims()[4],
        ),
        _ => {
            return Err(FireError::ShapeMismatch(format!(
                "fractional_max_pool3d expects 4D [C, D, H, W] or 5D [N, C, D, H, W], got {}",
                x.shape()
            )));
        }
    };
    let (kd, kh, kw) = (kernel_size[0], kernel_size[1], kernel_size[2]);
    let (d_out, h_out, w_out) = (output_size[0], output_size[1], output_size[2]);
    if kd == 0 || kh == 0 || kw == 0 || d_out == 0 || h_out == 0 || w_out == 0 {
        return Err(FireError::InvalidArgument(format!(
            "fractional_max_pool3d requires positive kernel_size ({kernel_size:?}) and output_size ({output_size:?})"
        )));
    }
    if d_in < kd + d_out - 1 || h_in < kh + h_out - 1 || w_in < kw + w_out - 1 {
        return Err(FireError::InvalidArgument(format!(
            "fractional_max_pool3d: output_size ({d_out}, {h_out}, {w_out}) + kernel_size ({kd}, {kh}, {kw}) - 1 exceeds input ({d_in}, {h_in}, {w_in})"
        )));
    }

    let out_dims: Vec<usize> = if unbatched {
        vec![c, d_out, h_out, w_out]
    } else {
        vec![n, c, d_out, h_out, w_out]
    };
    if x.device() == Device::Meta || n == 0 || c == 0 {
        return Ok((
            Tensor::zeros(&out_dims, x.dtype(), x.device())?,
            Tensor::zeros(&out_dims, DType::I64, x.device())?,
        ));
    }

    let samples = extract_fractional_samples(
        "fractional_max_pool3d",
        random_samples,
        unbatched,
        n,
        c,
        3,
        gen,
    )?;
    let planes = n * c;
    let in_hw = h_in * w_in;
    let in_dhw = d_in * in_hw;
    let out_dhw = d_out * h_out * w_out;
    let xd = x.to_f64_vec()?;
    let mut out_vals = vec![0.0f64; planes * out_dhw];
    let mut idx_vals = vec![0i64; planes * out_dhw];

    for p in 0..planes {
        let u_d = samples[p * 3];
        let u_h = samples[p * 3 + 1];
        let u_w = samples[p * 3 + 2];
        let depths = generate_fractional_intervals(u_d, d_in, d_out, kd);
        let rows = generate_fractional_intervals(u_h, h_in, h_out, kh);
        let cols = generate_fractional_intervals(u_w, w_in, w_out, kw);
        let in_base = p * in_dhw;
        let out_base = p * out_dhw;

        for (od, &d0) in depths.iter().enumerate() {
            for (oh, &h0) in rows.iter().enumerate() {
                for (ow, &w0) in cols.iter().enumerate() {
                    let mut best_val = f64::NEG_INFINITY;
                    let mut best_idx = (d0 * in_hw + h0 * w_in + w0) as i64;
                    let mut first = true;
                    for id in d0..(d0 + kd) {
                        let d_off = id * in_hw;
                        for ih in h0..(h0 + kh) {
                            let h_off = d_off + ih * w_in;
                            for iw in w0..(w0 + kw) {
                                let flat = h_off + iw;
                                let v = xd[in_base + flat];
                                if first || v > best_val || v.is_nan() {
                                    best_val = v;
                                    best_idx = flat as i64;
                                    first = false;
                                }
                            }
                        }
                    }
                    let o_pos = out_base + (od * h_out + oh) * w_out + ow;
                    out_vals[o_pos] = best_val;
                    idx_vals[o_pos] = best_idx;
                }
            }
        }
    }

    let out_raw = f64_vec_to_tensor(&out_vals, &out_dims, x.dtype(), x.device())?;
    let indices_t = Tensor::from_i64(&idx_vals, &out_dims, x.device())?;
    let in_dims = x.dims().to_vec();
    let in_numel = x.numel();

    let tracked = apply_custom_function(
        std::slice::from_ref(x),
        out_raw,
        std::slice::from_ref(&indices_t),
        move |saved, grad_out| {
            let idx = &saved[0];
            if grad_out.device() == Device::Meta || in_numel == 0 {
                return Ok(vec![Some(Tensor::zeros(
                    &in_dims,
                    grad_out.dtype(),
                    grad_out.device(),
                )?)]);
            }
            let go_flat = grad_out.contiguous()?.reshape(&[planes, out_dhw])?;
            let idx_flat = idx.contiguous()?.reshape(&[planes, out_dhw])?;
            let zeros = Tensor::zeros(&[planes, in_dhw], grad_out.dtype(), grad_out.device())?;
            let grad_in = zeros
                .scatter_add(1, &idx_flat, &go_flat)?
                .reshape(&in_dims)?;
            Ok(vec![Some(grad_in)])
        },
    )?;
    Ok((tracked, indices_t))
}

/// 3D fractional max pooling returning `(output, indices)` with exact PyTorch pseudorandom
/// grid intervals and scatter-add backward, matching `torch.nn.functional.fractional_max_pool3d`.
pub fn fractional_max_pool3d(
    x: &Tensor,
    kernel_size: [usize; 3],
    output_size: [usize; 3],
    random_samples: Option<&Tensor>,
) -> FireResult<(Tensor, Tensor)> {
    fractional_max_pool3d_with_gen(x, kernel_size, output_size, random_samples, None)
}

/// Partial inverse of 1D max pooling scattering pooled values to `indices` with exact gather backward,
/// matching `torch.nn.functional.max_unpool1d`.
pub fn max_unpool1d(
    input: &Tensor,
    indices: &Tensor,
    kernel_size: usize,
    stride: Option<usize>,
    padding: usize,
    output_size: Option<usize>,
) -> FireResult<Tensor> {
    validate_float_single("max_unpool1d", input)?;
    if input.device() != indices.device() {
        return Err(FireError::DeviceMismatch(format!(
            "max_unpool1d: input on {} differs from indices on {}",
            input.device(),
            indices.device()
        )));
    }
    if !matches!(indices.dtype(), DType::I32 | DType::I64) {
        return Err(FireError::DTypeMismatch(format!(
            "max_unpool1d: indices must be I32 or I64, got {}",
            indices.dtype()
        )));
    }
    if input.shape() != indices.shape() {
        return Err(FireError::ShapeMismatch(format!(
            "max_unpool1d: input shape {} != indices shape {}",
            input.shape(),
            indices.shape()
        )));
    }
    let s = stride.unwrap_or(kernel_size);
    if kernel_size == 0 || s == 0 {
        return Err(FireError::InvalidArgument(format!(
            "max_unpool1d requires positive kernel_size ({kernel_size}) and stride ({s})"
        )));
    }

    let (unbatched, n, c, l_in) = match input.rank() {
        2 => (true, 1usize, input.dims()[0], input.dims()[1]),
        3 => (false, input.dims()[0], input.dims()[1], input.dims()[2]),
        _ => {
            return Err(FireError::ShapeMismatch(format!(
                "max_unpool1d expects 2D [C, L] or 3D [N, C, L], got {}",
                input.shape()
            )));
        }
    };
    let l_out = compute_max_unpool_dim("max_unpool1d", l_in, kernel_size, s, padding, output_size)?;
    let out_dims: Vec<usize> = if unbatched {
        vec![c, l_out]
    } else {
        vec![n, c, l_out]
    };
    if input.numel() == 0 || input.device() == Device::Meta {
        return Tensor::zeros(&out_dims, input.dtype(), input.device());
    }

    let planes = n * c;
    let src_flat = input.contiguous()?.reshape(&[planes, l_in])?;
    let idx_flat = indices.contiguous()?.reshape(&[planes, l_in])?;
    let zeros = Tensor::zeros(&[planes, l_out], input.dtype(), input.device())?;
    zeros.scatter(1, &idx_flat, &src_flat)?.reshape(&out_dims)
}

/// Partial inverse of 3D max pooling scattering pooled values to `indices` with exact gather backward,
/// matching `torch.nn.functional.max_unpool3d`.
pub fn max_unpool3d(
    input: &Tensor,
    indices: &Tensor,
    kernel_size: [usize; 3],
    stride: Option<[usize; 3]>,
    padding: [usize; 3],
    output_size: Option<[usize; 3]>,
) -> FireResult<Tensor> {
    validate_float_single("max_unpool3d", input)?;
    if input.device() != indices.device() {
        return Err(FireError::DeviceMismatch(format!(
            "max_unpool3d: input on {} differs from indices on {}",
            input.device(),
            indices.device()
        )));
    }
    if !matches!(indices.dtype(), DType::I32 | DType::I64) {
        return Err(FireError::DTypeMismatch(format!(
            "max_unpool3d: indices must be I32 or I64, got {}",
            indices.dtype()
        )));
    }
    if input.shape() != indices.shape() {
        return Err(FireError::ShapeMismatch(format!(
            "max_unpool3d: input shape {} != indices shape {}",
            input.shape(),
            indices.shape()
        )));
    }
    let s = stride.unwrap_or(kernel_size);
    if kernel_size.contains(&0) || s.contains(&0) {
        return Err(FireError::InvalidArgument(format!(
            "max_unpool3d requires positive kernel_size ({kernel_size:?}) and stride ({s:?})"
        )));
    }

    let (unbatched, n, c, d_in, h_in, w_in) = match input.rank() {
        4 => (
            true,
            1usize,
            input.dims()[0],
            input.dims()[1],
            input.dims()[2],
            input.dims()[3],
        ),
        5 => (
            false,
            input.dims()[0],
            input.dims()[1],
            input.dims()[2],
            input.dims()[3],
            input.dims()[4],
        ),
        _ => {
            return Err(FireError::ShapeMismatch(format!(
                "max_unpool3d expects 4D [C, D, H, W] or 5D [N, C, D, H, W], got {}",
                input.shape()
            )));
        }
    };
    let d_out = compute_max_unpool_dim(
        "max_unpool3d",
        d_in,
        kernel_size[0],
        s[0],
        padding[0],
        output_size.map(|o| o[0]),
    )?;
    let h_out = compute_max_unpool_dim(
        "max_unpool3d",
        h_in,
        kernel_size[1],
        s[1],
        padding[1],
        output_size.map(|o| o[1]),
    )?;
    let w_out = compute_max_unpool_dim(
        "max_unpool3d",
        w_in,
        kernel_size[2],
        s[2],
        padding[2],
        output_size.map(|o| o[2]),
    )?;
    let out_dims: Vec<usize> = if unbatched {
        vec![c, d_out, h_out, w_out]
    } else {
        vec![n, c, d_out, h_out, w_out]
    };
    if input.numel() == 0 || input.device() == Device::Meta {
        return Tensor::zeros(&out_dims, input.dtype(), input.device());
    }

    let planes = n * c;
    let in_dhw = d_in * h_in * w_in;
    let out_dhw = d_out * h_out * w_out;
    let src_flat = input.contiguous()?.reshape(&[planes, in_dhw])?;
    let idx_flat = indices.contiguous()?.reshape(&[planes, in_dhw])?;
    let zeros = Tensor::zeros(&[planes, out_dhw], input.dtype(), input.device())?;
    zeros.scatter(1, &idx_flat, &src_flat)?.reshape(&out_dims)
}

/// 3D padding over 4D `[C, D, H, W]` or 5D `[N, C, D, H, W]` tensors supporting `"constant"`,
/// `"reflect"`, `"replicate"`, and `"circular"` modes with exact analytical backward.
///
/// `pad` follows PyTorch's last-dimension-first convention:
/// `[pad_left, pad_right, pad_top, pad_bottom, pad_front, pad_back]`.
pub fn pad3d_mode(x: &Tensor, pad: [isize; 6], mode: &str, value: f64) -> FireResult<Tensor> {
    validate_float_single("pad3d_mode", x)?;
    if x.rank() != 4 && x.rank() != 5 {
        return Err(FireError::ShapeMismatch(format!(
            "pad3d_mode expects 4D [C, D, H, W] or 5D [N, C, D, H, W] input, got {}",
            x.shape()
        )));
    }
    let pad_mode = match mode {
        "constant" => PadMode::Constant,
        "reflect" => PadMode::Reflect,
        "replicate" => PadMode::Replicate,
        "circular" => PadMode::Circular,
        other => {
            return Err(FireError::InvalidArgument(format!(
                "pad3d_mode: unsupported mode '{other}' (expected \"constant\", \"reflect\", \"replicate\", or \"circular\")"
            )));
        }
    };
    x.pad_with_mode(&pad, pad_mode, value)
}

// ============================================================================
// PART 1B: Differentiable Functional Losses
// ============================================================================

/// Soft margin logistic loss `log(1 + exp(-target * input))` (`softplus(-target * input)`),
/// matching `torch.nn.functional.soft_margin_loss`.
pub fn soft_margin_loss(
    input: &Tensor,
    target: &Tensor,
    reduction: ReductionMode,
) -> FireResult<Tensor> {
    validate_float_pair("soft_margin_loss", input, target)?;
    if input.shape() != target.shape() {
        return Err(FireError::ShapeMismatch(format!(
            "soft_margin_loss expects matching shapes, got {} vs {}",
            input.shape(),
            target.shape()
        )));
    }
    let neg_prod = input.mul(target)?.neg()?;
    let elem = neg_prod.softplus(1.0, 20.0)?;
    apply_reduction_mode(&elem, reduction)
}

/// Multi-class hinge margin loss matching `torch.nn.functional.multi_margin_loss`.
///
/// Per sample `i` with target class `y_i`:
/// `loss[i] = (1 / C) * sum_{j != y_i} max(0, margin - x[i, y_i] + x[i, j])^p * w[y_i]`.
pub fn multi_margin_loss(
    input: &Tensor,
    target: &Tensor,
    p: usize,
    margin: f64,
    weight: Option<&Tensor>,
    reduction: ReductionMode,
) -> FireResult<Tensor> {
    validate_float_single("multi_margin_loss", input)?;
    if input.device() != target.device() {
        return Err(FireError::DeviceMismatch(format!(
            "multi_margin_loss: input on {} differs from target on {}",
            input.device(),
            target.device()
        )));
    }
    if !matches!(target.dtype(), DType::I32 | DType::I64) {
        return Err(FireError::DTypeMismatch(format!(
            "multi_margin_loss target must be I32 or I64, got {}",
            target.dtype()
        )));
    }
    if p != 1 && p != 2 {
        return Err(FireError::InvalidArgument(format!(
            "multi_margin_loss only supports p=1 or p=2, got p={p}"
        )));
    }
    if !margin.is_finite() {
        return Err(FireError::InvalidArgument(format!(
            "multi_margin_loss margin must be finite, got {margin}"
        )));
    }

    let (unbatched, inp_2d, tgt_1d) = match input.rank() {
        1 => {
            if target.rank() != 0 {
                return Err(FireError::ShapeMismatch(format!(
                    "multi_margin_loss 1D input {} requires 0D target, got {}",
                    input.shape(),
                    target.shape()
                )));
            }
            (true, input.unsqueeze(0)?, target.reshape(&[1])?)
        }
        2 => {
            if target.rank() != 1 || target.dims()[0] != input.dims()[0] {
                return Err(FireError::ShapeMismatch(format!(
                    "multi_margin_loss input {} incompatible with target {}",
                    input.shape(),
                    target.shape()
                )));
            }
            (false, input.clone(), target.clone())
        }
        r => {
            return Err(FireError::ShapeMismatch(format!(
                "multi_margin_loss expects 1D or 2D input, got rank {r}"
            )));
        }
    };

    let (n, c) = (inp_2d.dims()[0], inp_2d.dims()[1]);
    if c == 0 {
        return Err(FireError::InvalidArgument(
            "multi_margin_loss requires number of classes C > 0".into(),
        ));
    }
    if let Some(w) = weight {
        validate_float_single("multi_margin_loss weight", w)?;
        if w.rank() != 1 || w.dims()[0] != c {
            return Err(FireError::ShapeMismatch(format!(
                "multi_margin_loss weight expected shape [{c}], got {}",
                w.shape()
            )));
        }
        if w.device() != input.device() {
            return Err(FireError::DeviceMismatch(format!(
                "multi_margin_loss weight on {} differs from input on {}",
                w.device(),
                input.device()
            )));
        }
        if w.dtype() != input.dtype() {
            return Err(FireError::DTypeMismatch(format!(
                "multi_margin_loss weight dtype {} differs from input dtype {}",
                w.dtype(),
                input.dtype()
            )));
        }
    }

    if n == 0 {
        let empty = Tensor::zeros(&[0], input.dtype(), input.device())?;
        return apply_reduction_mode(&empty, reduction);
    }

    if input.device() != Device::Meta {
        let _ = tgt_1d.to_index_usize_vec(c, "multi_margin_loss")?;
    }

    let tgt_col = tgt_1d.unsqueeze(1)?;
    let x_y = inp_2d.gather(1, &tgt_col)?;
    let margin_t = scalar_like(margin, &inp_2d)?;
    let hinge = margin_t.sub(&x_y)?.add(&inp_2d)?.relu()?;
    let powered = if p == 2 { hinge.mul(&hinge)? } else { hinge };
    let masked = powered.scatter_scalar(1, &tgt_col, 0.0)?;
    let inv_c = scalar_like(1.0 / (c as f64), &inp_2d)?;
    let mut per_sample = masked.sum_dim(1, false)?.mul(&inv_c)?;
    if let Some(w) = weight {
        let w_y = w.index_select(0, &tgt_1d)?;
        per_sample = per_sample.mul(&w_y)?;
    }

    let out = apply_reduction_mode(&per_sample, reduction)?;
    if unbatched && reduction == ReductionMode::None {
        out.squeeze_dim(0)
    } else {
        Ok(out)
    }
}

/// Multi-label multi-class hinge margin loss matching `torch.nn.functional.multilabel_margin_loss`.
///
/// Each row of integer `target` lists positive class indices terminated by `-1`.
pub fn multilabel_margin_loss(
    input: &Tensor,
    target: &Tensor,
    reduction: ReductionMode,
) -> FireResult<Tensor> {
    validate_float_single("multilabel_margin_loss", input)?;
    if input.device() != target.device() {
        return Err(FireError::DeviceMismatch(format!(
            "multilabel_margin_loss: input on {} differs from target on {}",
            input.device(),
            target.device()
        )));
    }
    if !matches!(target.dtype(), DType::I32 | DType::I64) {
        return Err(FireError::DTypeMismatch(format!(
            "multilabel_margin_loss target must be I32 or I64, got {}",
            target.dtype()
        )));
    }
    if input.shape() != target.shape() {
        return Err(FireError::ShapeMismatch(format!(
            "multilabel_margin_loss expects matching input and target shapes, got {} vs {}",
            input.shape(),
            target.shape()
        )));
    }

    let (unbatched, n, c) = match input.rank() {
        1 => (true, 1usize, input.dims()[0]),
        2 => (false, input.dims()[0], input.dims()[1]),
        r => {
            return Err(FireError::ShapeMismatch(format!(
                "multilabel_margin_loss expects 1D [C] or 2D [N, C] input, got rank {r}"
            )));
        }
    };
    if c == 0 {
        return Err(FireError::InvalidArgument(
            "multilabel_margin_loss requires number of classes C > 0".into(),
        ));
    }

    let out_shape: Vec<usize> = match reduction {
        ReductionMode::None => {
            if unbatched {
                Vec::new()
            } else {
                vec![n]
            }
        }
        ReductionMode::Mean | ReductionMode::Sum => Vec::new(),
    };
    if input.device() == Device::Meta {
        return Tensor::zeros(&out_shape, input.dtype(), Device::Meta);
    }
    if n == 0 {
        let empty = Tensor::zeros(&[0], input.dtype(), input.device())?;
        return apply_reduction_mode(&empty, reduction);
    }

    let x_vals = input.to_f64_vec()?;
    let tgt_vals: Vec<i64> = match target.dtype() {
        DType::I32 => target.to_i32_vec()?.into_iter().map(i64::from).collect(),
        DType::I64 => target.to_i64_vec()?,
        dt => {
            return Err(FireError::DTypeMismatch(format!(
                "multilabel_margin_loss target must be I32 or I64, got {dt}"
            )));
        }
    };

    let mut row_pos_classes: Vec<Vec<usize>> = Vec::with_capacity(n);
    let mut row_is_target: Vec<Vec<bool>> = Vec::with_capacity(n);
    let mut per_sample_losses = vec![0.0f64; n];
    let inv_c = 1.0 / (c as f64);

    for (i, loss_slot) in per_sample_losses.iter_mut().enumerate() {
        let base = i * c;
        let mut is_tgt = vec![false; c];
        let mut pos_list = Vec::new();
        for k in 0..c {
            let t = tgt_vals[base + k];
            if t == -1 {
                break;
            }
            if t < 0 || (t as usize) >= c {
                return Err(FireError::OutOfBounds(format!(
                    "multilabel_margin_loss target value {t} out of bounds [0, {c}) (or -1 terminator)"
                )));
            }
            let tu = t as usize;
            is_tgt[tu] = true;
            pos_list.push(tu);
        }

        let mut sum = 0.0f64;
        for &t in &pos_list {
            let x_t = x_vals[base + t];
            for (j, &flag) in is_tgt.iter().enumerate() {
                if !flag {
                    let z = 1.0 - (x_t - x_vals[base + j]);
                    if z > 0.0 {
                        sum += z;
                    }
                }
            }
        }
        *loss_slot = sum * inv_c;
        row_pos_classes.push(pos_list);
        row_is_target.push(is_tgt);
    }

    let out_vals: Vec<f64> = match reduction {
        ReductionMode::None => per_sample_losses,
        ReductionMode::Sum => vec![per_sample_losses.iter().sum()],
        ReductionMode::Mean => vec![per_sample_losses.iter().sum::<f64>() / (n as f64)],
    };
    let out_raw = f64_vec_to_tensor(&out_vals, &out_shape, input.dtype(), input.device())?;

    let in_shape = input.dims().to_vec();
    let in_dtype = input.dtype();
    let in_device = input.device();

    apply_custom_function(
        std::slice::from_ref(input),
        out_raw,
        &[],
        move |_saved, grad_output| {
            let go = grad_output.to_f64_vec()?;
            let mut gx = vec![0.0f64; n * c];
            for i in 0..n {
                let scale = match reduction {
                    ReductionMode::None => go[i],
                    ReductionMode::Sum => go[0],
                    ReductionMode::Mean => go[0] / (n as f64),
                } * inv_c;
                if scale == 0.0 {
                    continue;
                }
                let base = i * c;
                let is_tgt = &row_is_target[i];
                for &t in &row_pos_classes[i] {
                    let x_t = x_vals[base + t];
                    for (j, &flag) in is_tgt.iter().enumerate() {
                        if !flag {
                            let z = 1.0 - (x_t - x_vals[base + j]);
                            if z > 0.0 {
                                gx[base + t] -= scale;
                                gx[base + j] += scale;
                            }
                        }
                    }
                }
            }
            let grad_t = f64_vec_to_tensor(&gx, &in_shape, in_dtype, in_device)?;
            Ok(vec![Some(grad_t)])
        },
    )
}

/// Multi-label soft margin loss matching `torch.nn.functional.multilabel_soft_margin_loss`:
/// `-(1 / C) * sum_j (y_j * log_sigmoid(x_j) + (1 - y_j) * log_sigmoid(-x_j)) * w_j`.
pub fn multilabel_soft_margin_loss(
    input: &Tensor,
    target: &Tensor,
    weight: Option<&Tensor>,
    reduction: ReductionMode,
) -> FireResult<Tensor> {
    validate_float_pair("multilabel_soft_margin_loss", input, target)?;
    if input.rank() == 0 {
        return Err(FireError::ShapeMismatch(
            "multilabel_soft_margin_loss expects rank >= 1 input, got 0D".into(),
        ));
    }
    if input.shape() != target.shape() {
        return Err(FireError::ShapeMismatch(format!(
            "multilabel_soft_margin_loss expects matching shapes, got {} vs {}",
            input.shape(),
            target.shape()
        )));
    }
    let c = input.dims()[input.rank() - 1];
    if c == 0 {
        return Err(FireError::InvalidArgument(
            "multilabel_soft_margin_loss requires class dim > 0".into(),
        ));
    }
    if let Some(w) = weight {
        validate_float_pair("multilabel_soft_margin_loss weight", input, w)?;
    }

    let one = scalar_like(1.0, input)?;
    let term1 = target.mul(&input.logsigmoid()?)?;
    let term2 = one.sub(target)?.mul(&input.neg()?.logsigmoid()?)?;
    let mut loss = term1.add(&term2)?.neg()?;
    if let Some(w) = weight {
        loss = loss.mul(w)?;
    }
    let inv_c = scalar_like(1.0 / (c as f64), &loss)?;
    let per_sample = loss.sum_dim(-1, false)?.mul(&inv_c)?;
    apply_reduction_mode(&per_sample, reduction)
}

/// Triplet margin loss with a custom differentiable distance function (defaulting to pairwise L2),
/// matching `torch.nn.functional.triplet_margin_with_distance_loss`.
#[allow(clippy::type_complexity)]
pub fn triplet_margin_with_distance_loss(
    anchor: &Tensor,
    positive: &Tensor,
    negative: &Tensor,
    distance_fn: Option<&dyn Fn(&Tensor, &Tensor) -> FireResult<Tensor>>,
    margin: f64,
    swap: bool,
    reduction: ReductionMode,
) -> FireResult<Tensor> {
    validate_float_pair("triplet_margin_with_distance_loss", anchor, positive)?;
    validate_float_pair("triplet_margin_with_distance_loss", anchor, negative)?;
    if !margin.is_finite() || margin < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "triplet_margin_with_distance_loss margin must be finite and >= 0, got {margin}"
        )));
    }
    if anchor.shape() != positive.shape() || anchor.shape() != negative.shape() {
        return Err(FireError::ShapeMismatch(format!(
            "triplet_margin_with_distance_loss expects matching shapes, got {}, {}, {}",
            anchor.shape(),
            positive.shape(),
            negative.shape()
        )));
    }

    let (d_pos, mut d_neg) = match distance_fn {
        Some(f) => (f(anchor, positive)?, f(anchor, negative)?),
        None => (
            anchor.pairwise_distance(positive, 2.0, 1e-6, false)?,
            anchor.pairwise_distance(negative, 2.0, 1e-6, false)?,
        ),
    };
    if swap {
        let d_pn = match distance_fn {
            Some(f) => f(positive, negative)?,
            None => positive.pairwise_distance(negative, 2.0, 1e-6, false)?,
        };
        d_neg = d_neg.minimum(&d_pn)?;
    }
    let margin_t = scalar_like(margin, &d_pos)?;
    let elem = d_pos.sub(&d_neg)?.add(&margin_t)?.clamp(Some(0.0), None)?;
    apply_reduction_mode(&elem, reduction)
}

// ============================================================================
// PART 2: Activation, Pooling, & CrossEntropy `Module` Wrappers
// ============================================================================

macro_rules! impl_stateless_activation_module {
    ($name:ident, $doc:expr, $method:expr) => {
        #[doc = $doc]
        #[derive(Debug, Clone)]
        pub struct $name {
            training: bool,
        }

        impl $name {
            pub fn new() -> Self {
                Self { training: true }
            }

            pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
                let f: fn(&Tensor) -> FireResult<Tensor> = $method;
                f(x)
            }
        }

        impl Default for $name {
            fn default() -> Self {
                Self::new()
            }
        }

        impl Module for $name {
            fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
                Self::forward(self, x)
            }

            fn parameters(&self) -> Vec<Tensor> {
                Vec::new()
            }

            fn named_parameters(&self) -> Vec<(String, Tensor)> {
                Vec::new()
            }

            fn train(&mut self, mode: bool) {
                self.training = mode;
            }

            fn is_training(&self) -> bool {
                self.training
            }
        }
    };
}

impl_stateless_activation_module!(
    ReLU,
    "ReLU activation module matching `torch.nn.ReLU`.",
    Tensor::relu
);
impl_stateless_activation_module!(
    GELU,
    "GELU activation module matching `torch.nn.GELU`.",
    Tensor::gelu
);
impl_stateless_activation_module!(
    SiLU,
    "SiLU/Swish activation module matching `torch.nn.SiLU`.",
    Tensor::silu
);
impl_stateless_activation_module!(
    Sigmoid,
    "Sigmoid activation module matching `torch.nn.Sigmoid`.",
    Tensor::sigmoid
);
impl_stateless_activation_module!(
    Tanh,
    "Tanh activation module matching `torch.nn.Tanh`.",
    Tensor::tanh
);
impl_stateless_activation_module!(
    ReLU6,
    "ReLU6 activation module matching `torch.nn.ReLU6`.",
    relu6
);
impl_stateless_activation_module!(
    Tanhshrink,
    "Tanhshrink activation module matching `torch.nn.Tanhshrink`.",
    tanhshrink
);

/// Softmax activation module along `dim`, matching `torch.nn.Softmax`.
#[derive(Debug, Clone)]
pub struct Softmax {
    pub dim: isize,
    training: bool,
}

impl Softmax {
    pub fn new(dim: isize) -> Self {
        Self {
            dim,
            training: true,
        }
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        x.softmax(self.dim)
    }
}

impl Default for Softmax {
    fn default() -> Self {
        Self::new(-1)
    }
}

impl Module for Softmax {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Softmax::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn is_training(&self) -> bool {
        self.training
    }
}

/// 2D channel-wise softmax over 3D `[C, H, W]` or 4D `[N, C, H, W]` inputs matching `torch.nn.Softmax2d`.
#[derive(Debug, Clone)]
pub struct Softmax2d {
    training: bool,
}

impl Softmax2d {
    pub fn new() -> Self {
        Self { training: true }
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        if x.rank() != 3 && x.rank() != 4 {
            return Err(FireError::ShapeMismatch(format!(
                "Softmax2d expects 3D [C, H, W] or 4D [N, C, H, W] input, got {}",
                x.shape()
            )));
        }
        x.softmax(-3)
    }
}

impl Default for Softmax2d {
    fn default() -> Self {
        Self::new()
    }
}

impl Module for Softmax2d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Softmax2d::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn is_training(&self) -> bool {
        self.training
    }
}

/// LogSoftmax activation module along `dim`, matching `torch.nn.LogSoftmax`.
#[derive(Debug, Clone)]
pub struct LogSoftmax {
    pub dim: isize,
    training: bool,
}

impl LogSoftmax {
    pub fn new(dim: isize) -> Self {
        Self {
            dim,
            training: true,
        }
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        x.log_softmax(self.dim)
    }
}

impl Default for LogSoftmax {
    fn default() -> Self {
        Self::new(-1)
    }
}

impl Module for LogSoftmax {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        LogSoftmax::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn is_training(&self) -> bool {
        self.training
    }
}

/// Softmin activation module along `dim`, matching `torch.nn.Softmin`.
#[derive(Debug, Clone)]
pub struct Softmin {
    pub dim: isize,
    training: bool,
}

impl Softmin {
    pub fn new(dim: isize) -> Self {
        Self {
            dim,
            training: true,
        }
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        softmin(x, self.dim)
    }
}

impl Default for Softmin {
    fn default() -> Self {
        Self::new(-1)
    }
}

impl Module for Softmin {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Softmin::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn is_training(&self) -> bool {
        self.training
    }
}

/// Randomized Leaky ReLU module matching `torch.nn.RReLU`.
pub struct RReLU {
    pub lower: f64,
    pub upper: f64,
    training: bool,
    rng: Mutex<Generator>,
}

impl RReLU {
    /// Creates an `RReLU` module (`lower <= upper`; PyTorch defaults: `1/8`, `1/3`).
    pub fn new(lower: f64, upper: f64, seed: u64) -> FireResult<Self> {
        if !lower.is_finite() || !upper.is_finite() || lower > upper {
            return Err(FireError::InvalidArgument(format!(
                "RReLU requires finite lower <= upper, got lower={lower}, upper={upper}"
            )));
        }
        Ok(Self {
            lower,
            upper,
            training: true,
            rng: Mutex::new(Generator::new(seed)),
        })
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        let mut guard = self.rng.lock().unwrap_or_else(|e| e.into_inner());
        rrelu(x, self.lower, self.upper, self.training, Some(&mut *guard))
    }
}

impl Default for RReLU {
    fn default() -> Self {
        Self {
            lower: 1.0 / 8.0,
            upper: 1.0 / 3.0,
            training: true,
            rng: Mutex::new(Generator::new(0)),
        }
    }
}

impl Clone for RReLU {
    fn clone(&self) -> Self {
        let gen = self.rng.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Self {
            lower: self.lower,
            upper: self.upper,
            training: self.training,
            rng: Mutex::new(gen),
        }
    }
}

impl fmt::Debug for RReLU {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RReLU")
            .field("lower", &self.lower)
            .field("upper", &self.upper)
            .field("training", &self.training)
            .finish()
    }
}

impl Module for RReLU {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        RReLU::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn is_training(&self) -> bool {
        self.training
    }
}

/// Hard shrinkage activation module matching `torch.nn.Hardshrink`.
#[derive(Debug, Clone)]
pub struct Hardshrink {
    pub lambd: f64,
    training: bool,
}

impl Hardshrink {
    pub fn new(lambd: f64) -> FireResult<Self> {
        if !lambd.is_finite() || lambd < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "Hardshrink lambd must be finite and >= 0, got {lambd}"
            )));
        }
        Ok(Self {
            lambd,
            training: true,
        })
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        hardshrink(x, self.lambd)
    }
}

impl Default for Hardshrink {
    fn default() -> Self {
        Self {
            lambd: 0.5,
            training: true,
        }
    }
}

impl Module for Hardshrink {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Hardshrink::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn is_training(&self) -> bool {
        self.training
    }
}

/// Soft shrinkage activation module matching `torch.nn.Softshrink`.
#[derive(Debug, Clone)]
pub struct Softshrink {
    pub lambd: f64,
    training: bool,
}

impl Softshrink {
    pub fn new(lambd: f64) -> FireResult<Self> {
        if !lambd.is_finite() || lambd < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "Softshrink lambd must be finite and >= 0, got {lambd}"
            )));
        }
        Ok(Self {
            lambd,
            training: true,
        })
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        softshrink(x, self.lambd)
    }
}

impl Default for Softshrink {
    fn default() -> Self {
        Self {
            lambd: 0.5,
            training: true,
        }
    }
}

impl Module for Softshrink {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Softshrink::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn is_training(&self) -> bool {
        self.training
    }
}

/// Threshold activation module matching `torch.nn.Threshold`.
#[derive(Debug, Clone)]
pub struct Threshold {
    pub threshold: f64,
    pub value: f64,
    training: bool,
}

impl Threshold {
    pub fn new(threshold: f64, value: f64) -> FireResult<Self> {
        if !threshold.is_finite() || !value.is_finite() {
            return Err(FireError::InvalidArgument(format!(
                "Threshold requires finite threshold ({threshold}) and value ({value})"
            )));
        }
        Ok(Self {
            threshold,
            value,
            training: true,
        })
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        threshold(x, self.threshold, self.value)
    }
}

impl Module for Threshold {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Threshold::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn is_training(&self) -> bool {
        self.training
    }
}

/// 2D average pooling module matching `torch.nn.AvgPool2d`.
#[derive(Debug, Clone)]
pub struct AvgPool2d {
    pub kernel_size: [usize; 2],
    pub stride: Option<[usize; 2]>,
    pub padding: [usize; 2],
    pub ceil_mode: bool,
    pub count_include_pad: bool,
    training: bool,
}

impl AvgPool2d {
    pub fn new(
        kernel_size: [usize; 2],
        stride: Option<[usize; 2]>,
        padding: [usize; 2],
        ceil_mode: bool,
        count_include_pad: bool,
    ) -> FireResult<Self> {
        if kernel_size.contains(&0) || stride.is_some_and(|s| s.contains(&0)) {
            return Err(FireError::InvalidArgument(format!(
                "AvgPool2d requires positive kernel_size ({kernel_size:?}) and stride ({stride:?})"
            )));
        }
        Ok(Self {
            kernel_size,
            stride,
            padding,
            ceil_mode,
            count_include_pad,
            training: true,
        })
    }

    /// Runs 2D average pooling on 3D `[C, H, W]` or 4D `[N, C, H, W]` input.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        let unbatched = match x.rank() {
            3 => true,
            4 => false,
            _ => {
                return Err(FireError::ShapeMismatch(format!(
                    "AvgPool2d expects 3D [C, H, W] or 4D [N, C, H, W], got {}",
                    x.shape()
                )));
            }
        };
        let s = self.stride.unwrap_or(self.kernel_size);
        let x4 = if unbatched {
            x.unsqueeze(0)?
        } else {
            x.clone()
        };
        let out4 = if !self.ceil_mode {
            x4.avg_pool2d(self.kernel_size, s, self.padding, self.count_include_pad)?
        } else {
            x4.unsqueeze(2)?
                .avg_pool3d(
                    [1, self.kernel_size[0], self.kernel_size[1]],
                    Some([1, s[0], s[1]]),
                    [0, self.padding[0], self.padding[1]],
                    true,
                    self.count_include_pad,
                )?
                .squeeze_dim(2)?
        };
        if unbatched {
            out4.squeeze_dim(0)
        } else {
            Ok(out4)
        }
    }
}

impl Module for AvgPool2d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        AvgPool2d::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn is_training(&self) -> bool {
        self.training
    }
}

/// 2D max pooling module matching `torch.nn.MaxPool2d`.
#[derive(Debug, Clone)]
pub struct MaxPool2d {
    pub kernel_size: [usize; 2],
    pub stride: Option<[usize; 2]>,
    pub padding: [usize; 2],
    pub dilation: [usize; 2],
    pub ceil_mode: bool,
    training: bool,
}

impl MaxPool2d {
    pub fn new(
        kernel_size: [usize; 2],
        stride: Option<[usize; 2]>,
        padding: [usize; 2],
        dilation: [usize; 2],
        ceil_mode: bool,
    ) -> FireResult<Self> {
        if kernel_size.contains(&0)
            || stride.is_some_and(|s| s.contains(&0))
            || dilation.contains(&0)
        {
            return Err(FireError::InvalidArgument(format!(
                "MaxPool2d requires positive kernel_size ({kernel_size:?}), stride ({stride:?}), dilation ({dilation:?})"
            )));
        }
        Ok(Self {
            kernel_size,
            stride,
            padding,
            dilation,
            ceil_mode,
            training: true,
        })
    }

    /// Runs 2D max pooling returning `(values, argmax_indices)` on `[C, H, W]` or `[N, C, H, W]`.
    pub fn forward_with_indices(&self, x: &Tensor) -> FireResult<(Tensor, Tensor)> {
        let unbatched = match x.rank() {
            3 => true,
            4 => false,
            _ => {
                return Err(FireError::ShapeMismatch(format!(
                    "MaxPool2d expects 3D [C, H, W] or 4D [N, C, H, W], got {}",
                    x.shape()
                )));
            }
        };
        let s = self.stride.unwrap_or(self.kernel_size);
        let x4 = if unbatched {
            x.unsqueeze(0)?
        } else {
            x.clone()
        };
        let (v4, i4) = if !self.ceil_mode && self.dilation == [1, 1] {
            x4.max_pool2d(self.kernel_size, s, self.padding)?
        } else {
            let (v5, i5) = x4.unsqueeze(2)?.max_pool3d_with_indices(
                [1, self.kernel_size[0], self.kernel_size[1]],
                Some([1, s[0], s[1]]),
                [0, self.padding[0], self.padding[1]],
                [1, self.dilation[0], self.dilation[1]],
                self.ceil_mode,
            )?;
            (v5.squeeze_dim(2)?, i5.squeeze_dim(2)?)
        };
        if unbatched {
            Ok((v4.squeeze_dim(0)?, i4.squeeze_dim(0)?))
        } else {
            Ok((v4, i4))
        }
    }

    /// Runs 2D max pooling returning pooled values.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Ok(self.forward_with_indices(x)?.0)
    }
}

impl Module for MaxPool2d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        MaxPool2d::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn is_training(&self) -> bool {
        self.training
    }
}

/// Cross-entropy classification loss module matching `torch.nn.CrossEntropyLoss`.
#[derive(Debug, Clone)]
pub struct CrossEntropyLoss {
    pub weight: Option<Tensor>,
    pub ignore_index: i64,
    pub reduction: ReductionMode,
    pub label_smoothing: f32,
    training: bool,
}

impl CrossEntropyLoss {
    pub fn new(
        weight: Option<Tensor>,
        ignore_index: i64,
        reduction: ReductionMode,
        label_smoothing: f32,
    ) -> FireResult<Self> {
        if let Some(ref w) = weight {
            validate_float_single("CrossEntropyLoss weight", w)?;
            if w.rank() != 1 || w.dims()[0] == 0 {
                return Err(FireError::ShapeMismatch(format!(
                    "CrossEntropyLoss weight must be non-empty 1D [C], got {}",
                    w.shape()
                )));
            }
        }
        if !label_smoothing.is_finite() || !(0.0..=1.0).contains(&label_smoothing) {
            return Err(FireError::InvalidArgument(format!(
                "CrossEntropyLoss label_smoothing must be in [0.0, 1.0], got {label_smoothing}"
            )));
        }
        Ok(Self {
            weight: weight.map(|t| t.detach()),
            ignore_index,
            reduction,
            label_smoothing,
            training: true,
        })
    }

    /// Computes cross-entropy loss over logits (`[C]`, `[N, C]`, or `[N, C, d1, ...]`)
    /// and integer class targets (`[]`, `[N]`, or `[N, d1, ...]`).
    pub fn forward(&self, input: &Tensor, target: &Tensor) -> FireResult<Tensor> {
        if self.weight.is_none() && input.rank() == 2 && target.rank() == 1 {
            return input.cross_entropy_ext(
                target,
                CrossEntropyOpts {
                    ignore_index: self.ignore_index,
                    reduction: self.reduction,
                    label_smoothing: self.label_smoothing,
                },
            );
        }

        if self.label_smoothing == 0.0 {
            let class_dim: isize = if input.rank() == 1 { 0 } else { 1 };
            let log_probs = input.log_softmax(class_dim)?;
            let red = match self.reduction {
                ReductionMode::None => Reduction::None,
                ReductionMode::Mean => Reduction::Mean,
                ReductionMode::Sum => Reduction::Sum,
            };
            let nll = NLLLoss::new(self.weight.clone(), self.ignore_index, red)?;
            return nll.forward(&log_probs, target);
        }

        // General rank or weighted label-smoothed cross entropy
        validate_float_single("CrossEntropyLoss", input)?;
        if input.device() != target.device() {
            return Err(FireError::DeviceMismatch(format!(
                "CrossEntropyLoss: input on {} differs from target on {}",
                input.device(),
                target.device()
            )));
        }
        if !matches!(target.dtype(), DType::I32 | DType::I64) {
            return Err(FireError::DTypeMismatch(format!(
                "CrossEntropyLoss target must be I32 or I64, got {}",
                target.dtype()
            )));
        }

        let (inp_2d, tgt_1d, out_unreduced_shape) = if input.rank() == 1 {
            if target.rank() != 0 {
                return Err(FireError::ShapeMismatch(format!(
                    "CrossEntropyLoss 1D input {} requires 0D target, got {}",
                    input.shape(),
                    target.shape()
                )));
            }
            (input.unsqueeze(0)?, target.reshape(&[1])?, Vec::new())
        } else if input.rank() == 2 {
            if target.rank() != 1 || target.dims()[0] != input.dims()[0] {
                return Err(FireError::ShapeMismatch(format!(
                    "CrossEntropyLoss input {} incompatible with target {}",
                    input.shape(),
                    target.shape()
                )));
            }
            (input.clone(), target.clone(), vec![input.dims()[0]])
        } else if input.rank() > 2 {
            let n = input.dims()[0];
            let c = input.dims()[1];
            let mut expected_tgt = vec![n];
            expected_tgt.extend_from_slice(&input.dims()[2..]);
            if target.dims() != expected_tgt.as_slice() {
                return Err(FireError::ShapeMismatch(format!(
                    "CrossEntropyLoss input {} expects target {:?}, got {}",
                    input.shape(),
                    expected_tgt,
                    target.shape()
                )));
            }
            let mut perm = vec![0usize];
            for d in 2..input.rank() {
                perm.push(d);
            }
            perm.push(1);
            let m: usize = expected_tgt.iter().product();
            let flat_inp = input.permute(&perm)?.contiguous()?.reshape(&[m, c])?;
            let flat_tgt = target.contiguous()?.reshape(&[m])?;
            (flat_inp, flat_tgt, expected_tgt)
        } else {
            return Err(FireError::ShapeMismatch(format!(
                "CrossEntropyLoss expects input rank >= 1, got {}",
                input.shape()
            )));
        };

        if self.weight.is_none() {
            let out = inp_2d.cross_entropy_ext(
                &tgt_1d,
                CrossEntropyOpts {
                    ignore_index: self.ignore_index,
                    reduction: self.reduction,
                    label_smoothing: self.label_smoothing,
                },
            )?;
            return if self.reduction == ReductionMode::None {
                out.reshape(&out_unreduced_shape)
            } else {
                Ok(out)
            };
        }

        let c = inp_2d.dims()[1];
        let m = inp_2d.dims()[0];
        if c == 0 {
            return Err(FireError::InvalidArgument(
                "CrossEntropyLoss requires C > 0".into(),
            ));
        }
        let w = self.weight.as_ref().ok_or_else(|| {
            FireError::InvalidArgument("CrossEntropyLoss missing weight buffer".into())
        })?;
        if w.dims()[0] != c {
            return Err(FireError::ShapeMismatch(format!(
                "CrossEntropyLoss weight length {} != C={c}",
                w.dims()[0]
            )));
        }
        if w.device() != input.device() {
            return Err(FireError::DeviceMismatch(format!(
                "CrossEntropyLoss weight on {} differs from input on {}",
                w.device(),
                input.device()
            )));
        }
        if w.dtype() != input.dtype() {
            return Err(FireError::DTypeMismatch(format!(
                "CrossEntropyLoss weight dtype {} differs from input dtype {}",
                w.dtype(),
                input.dtype()
            )));
        }
        if m == 0 {
            let empty = Tensor::zeros(&out_unreduced_shape, input.dtype(), input.device())?;
            return apply_reduction_mode(&empty, self.reduction);
        }

        let valid_mask = tgt_1d.compare_scalar_i64(CompareOp::Ne, self.ignore_index)?;
        let ignore_mask = valid_mask.logical_not()?;
        let safe_tgt = tgt_1d.masked_fill_i64(&ignore_mask, 0)?;
        if input.device() != Device::Meta {
            let _ = safe_tgt.to_index_usize_vec(c, "CrossEntropyLoss")?;
        }

        let log_probs = inp_2d.log_softmax(1)?;
        let nll = log_probs
            .gather(1, &safe_tgt.unsqueeze(1)?)?
            .squeeze_dim(1)?
            .neg()?;
        let w_y = w
            .index_select(0, &safe_tgt)?
            .masked_fill(&ignore_mask, 0.0)?;
        let eps = f64::from(self.label_smoothing);
        let nll_term = nll.mul(&w_y)?.mul(&scalar_like(1.0 - eps, &nll)?)?;
        let smooth_term = log_probs
            .mul(&w.unsqueeze(0)?)?
            .sum_dim(1, false)?
            .neg()?
            .mul(&scalar_like(eps / (c as f64), &nll)?)?
            .masked_fill(&ignore_mask, 0.0)?;
        let per_sample = nll_term.add(&smooth_term)?;

        match self.reduction {
            ReductionMode::None => per_sample.reshape(&out_unreduced_shape),
            ReductionMode::Sum => per_sample.sum_dims(&[], false),
            ReductionMode::Mean => {
                let total_loss = per_sample.sum_dims(&[], false)?;
                let total_weight = w_y.sum_dims(&[], false)?;
                total_loss.div(&total_weight)
            }
        }
    }
}

impl Default for CrossEntropyLoss {
    fn default() -> Self {
        Self {
            weight: None,
            ignore_index: -100,
            reduction: ReductionMode::Mean,
            label_smoothing: 0.0,
            training: true,
        }
    }
}

impl Module for CrossEntropyLoss {
    fn forward(&self, _x: &Tensor) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "CrossEntropyLoss requires (input, target); call CrossEntropyLoss::forward(&input, &target)".into(),
        ))
    }

    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }

    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        match &self.weight {
            Some(w) => vec![("weight".to_string(), w.clone())],
            None => Vec::new(),
        }
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        if let Some(ref w) = self.weight {
            self.weight = Some(convert_tensor(w, device, dtype, false)?);
        }
        Ok(())
    }
}

// ============================================================================
// PART 3: Parameter Containers (`ParameterList`, `ParameterDict`)
// ============================================================================

/// Ordered container of trainable parameter tensors matching `torch.nn.ParameterList`.
#[derive(Debug, Clone)]
pub struct ParameterList {
    params: Vec<Tensor>,
    training: bool,
}

impl ParameterList {
    /// Creates an empty `ParameterList`.
    pub fn new() -> Self {
        Self {
            params: Vec::new(),
            training: true,
        }
    }

    /// Creates a `ParameterList` initialized from `params`.
    pub fn from_vec(params: Vec<Tensor>) -> Self {
        Self {
            params,
            training: true,
        }
    }

    /// Appends a parameter tensor to the list.
    pub fn push(&mut self, param: Tensor) {
        self.params.push(param);
    }

    /// Extends the list with parameter tensors from an iterator.
    pub fn extend<I: IntoIterator<Item = Tensor>>(&mut self, iter: I) {
        self.params.extend(iter);
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.params.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.params.is_empty()
    }

    #[inline]
    pub fn get(&self, index: usize) -> Option<&Tensor> {
        self.params.get(index)
    }

    #[inline]
    pub fn get_mut(&mut self, index: usize) -> Option<&mut Tensor> {
        self.params.get_mut(index)
    }

    #[inline]
    pub fn iter(&self) -> std::slice::Iter<'_, Tensor> {
        self.params.iter()
    }

    #[inline]
    pub fn as_slice(&self) -> &[Tensor] {
        &self.params
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        self.params.clone()
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.params
            .iter()
            .enumerate()
            .map(|(i, t)| (i.to_string(), t.clone()))
            .collect()
    }
}

impl Default for ParameterList {
    fn default() -> Self {
        Self::new()
    }
}

impl Module for ParameterList {
    fn forward(&self, _x: &Tensor) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "ParameterList does not implement forward()".into(),
        ))
    }

    fn parameters(&self) -> Vec<Tensor> {
        ParameterList::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        ParameterList::named_parameters(self)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        for p in &mut self.params {
            *p = convert_tensor(p, device, dtype, true)?;
        }
        Ok(())
    }
}

/// Ordered string-keyed dictionary of trainable parameter tensors matching `torch.nn.ParameterDict`.
#[derive(Debug, Clone)]
pub struct ParameterDict {
    params: BTreeMap<String, Tensor>,
    training: bool,
}

impl ParameterDict {
    /// Creates an empty `ParameterDict`.
    pub fn new() -> Self {
        Self {
            params: BTreeMap::new(),
            training: true,
        }
    }

    /// Creates a `ParameterDict` initialized from an existing `BTreeMap`.
    pub fn from_map(params: BTreeMap<String, Tensor>) -> Self {
        Self {
            params,
            training: true,
        }
    }

    /// Inserts or replaces a named parameter, returning the previous tensor if present.
    pub fn insert(&mut self, name: impl Into<String>, param: Tensor) -> Option<Tensor> {
        self.params.insert(name.into(), param)
    }

    /// Removes and returns the parameter stored under `name`, if present.
    pub fn remove(&mut self, name: &str) -> Option<Tensor> {
        self.params.remove(name)
    }

    #[inline]
    pub fn get(&self, name: &str) -> Option<&Tensor> {
        self.params.get(name)
    }

    #[inline]
    pub fn get_mut(&mut self, name: &str) -> Option<&mut Tensor> {
        self.params.get_mut(name)
    }

    #[inline]
    pub fn contains_key(&self, name: &str) -> bool {
        self.params.contains_key(name)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.params.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.params.is_empty()
    }

    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.params.keys().map(String::as_str)
    }

    pub fn values(&self) -> impl Iterator<Item = &Tensor> {
        self.params.values()
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &Tensor)> {
        self.params.iter().map(|(k, v)| (k.as_str(), v))
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        self.params.values().cloned().collect()
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.params
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect()
    }
}

impl Default for ParameterDict {
    fn default() -> Self {
        Self::new()
    }
}

impl Module for ParameterDict {
    fn forward(&self, _x: &Tensor) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "ParameterDict does not implement forward()".into(),
        ))
    }

    fn parameters(&self) -> Vec<Tensor> {
        ParameterDict::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        ParameterDict::named_parameters(self)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        for p in self.params.values_mut() {
            *p = convert_tensor(p, device, dtype, true)?;
        }
        Ok(())
    }
}

// ============================================================================
// PART 4: Thread-Safe Lazy Modules (`Send + Sync`, `Mutex<Option<Inner>>`)
// ============================================================================

/// Linear layer whose `in_features` is inferred lazily on the first `forward(&x)`,
/// matching `torch.nn.LazyLinear`.
pub struct LazyLinear {
    pub out_features: usize,
    pub bias: bool,
    seed: u64,
    device: Device,
    dtype: DType,
    training: bool,
    inner: Mutex<Option<Linear>>,
}

impl LazyLinear {
    pub fn new(out_features: usize, bias: bool, seed: u64, device: Device) -> FireResult<Self> {
        if out_features == 0 {
            return Err(FireError::InvalidArgument(
                "LazyLinear out_features must be > 0".into(),
            ));
        }
        Ok(Self {
            out_features,
            bias,
            seed,
            device,
            dtype: DType::F32,
            training: true,
            inner: Mutex::new(None),
        })
    }

    pub fn is_initialized(&self) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
    }

    pub fn in_features(&self) -> Option<usize> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(Linear::in_features)
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        if x.rank() < 2 {
            return Err(FireError::ShapeMismatch(format!(
                "LazyLinear expects rank >= 2 input [..., in_features], got {}",
                x.shape()
            )));
        }
        let layer = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if guard.is_none() {
                let in_features = x.dims()[x.rank() - 1];
                let mut lin = Linear::new(
                    in_features,
                    self.out_features,
                    self.bias,
                    self.seed,
                    self.device,
                )?;
                if self.dtype != DType::F32 {
                    lin.to_device_dtype(None, Some(self.dtype))?;
                }
                *guard = Some(lin);
            }
            guard
                .as_ref()
                .cloned()
                .ok_or_else(|| FireError::BackendError("LazyLinear initialization failed".into()))?
        };
        layer.forward(x)
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, Linear::parameters)
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, Linear::named_parameters)
    }
}

impl Clone for LazyLinear {
    fn clone(&self) -> Self {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Self {
            out_features: self.out_features,
            bias: self.bias,
            seed: self.seed,
            device: self.device,
            dtype: self.dtype,
            training: self.training,
            inner: Mutex::new(inner),
        }
    }
}

impl fmt::Debug for LazyLinear {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LazyLinear")
            .field("in_features", &self.in_features())
            .field("out_features", &self.out_features)
            .field("bias", &self.bias)
            .field("initialized", &self.is_initialized())
            .finish()
    }
}

impl Module for LazyLinear {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        LazyLinear::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        LazyLinear::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        LazyLinear::named_parameters(self)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        if let Some(d) = device {
            self.device = d;
        }
        if let Some(dt) = dtype {
            self.dtype = dt;
        }
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref mut lin) = *guard {
            lin.to_device_dtype(device, dtype)?;
        }
        Ok(())
    }
}

/// 1D convolution layer whose `in_channels` is inferred lazily on the first `forward(&x)`,
/// matching `torch.nn.LazyConv1d`.
pub struct LazyConv1d {
    pub out_channels: usize,
    pub kernel_size: usize,
    pub stride: usize,
    pub padding: usize,
    pub dilation: usize,
    pub groups: usize,
    pub bias: bool,
    seed: u64,
    device: Device,
    dtype: DType,
    training: bool,
    inner: Mutex<Option<Conv1d>>,
}

impl LazyConv1d {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        out_channels: usize,
        kernel_size: usize,
        stride: usize,
        padding: usize,
        dilation: usize,
        groups: usize,
        bias: bool,
        seed: u64,
        device: Device,
    ) -> FireResult<Self> {
        if out_channels == 0 || kernel_size == 0 || stride == 0 || dilation == 0 || groups == 0 {
            return Err(FireError::InvalidArgument(
                "LazyConv1d out_channels, kernel_size, stride, dilation, and groups must be > 0"
                    .into(),
            ));
        }
        if !out_channels.is_multiple_of(groups) {
            return Err(FireError::InvalidArgument(format!(
                "LazyConv1d out_channels ({out_channels}) must be divisible by groups ({groups})"
            )));
        }
        Ok(Self {
            out_channels,
            kernel_size,
            stride,
            padding,
            dilation,
            groups,
            bias,
            seed,
            device,
            dtype: DType::F32,
            training: true,
            inner: Mutex::new(None),
        })
    }

    pub fn is_initialized(&self) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
    }

    pub fn in_channels(&self) -> Option<usize> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|c| c.weight.dims()[1] * c.groups)
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        if x.rank() != 3 {
            return Err(FireError::ShapeMismatch(format!(
                "LazyConv1d expects 3D [N, C_in, L] input, got {}",
                x.shape()
            )));
        }
        let layer = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if guard.is_none() {
                let in_channels = x.dims()[1];
                let mut conv = Conv1d::new(
                    in_channels,
                    self.out_channels,
                    self.kernel_size,
                    self.stride,
                    self.padding,
                    self.dilation,
                    self.groups,
                    self.bias,
                    self.seed,
                    self.device,
                )?;
                if self.dtype != DType::F32 {
                    conv.to_device_dtype(None, Some(self.dtype))?;
                }
                *guard = Some(conv);
            }
            guard
                .as_ref()
                .cloned()
                .ok_or_else(|| FireError::BackendError("LazyConv1d initialization failed".into()))?
        };
        layer.forward(x)
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, Conv1d::parameters)
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, Conv1d::named_parameters)
    }
}

impl Clone for LazyConv1d {
    fn clone(&self) -> Self {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Self {
            out_channels: self.out_channels,
            kernel_size: self.kernel_size,
            stride: self.stride,
            padding: self.padding,
            dilation: self.dilation,
            groups: self.groups,
            bias: self.bias,
            seed: self.seed,
            device: self.device,
            dtype: self.dtype,
            training: self.training,
            inner: Mutex::new(inner),
        }
    }
}

impl fmt::Debug for LazyConv1d {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LazyConv1d")
            .field("in_channels", &self.in_channels())
            .field("out_channels", &self.out_channels)
            .field("kernel_size", &self.kernel_size)
            .field("initialized", &self.is_initialized())
            .finish()
    }
}

impl Module for LazyConv1d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        LazyConv1d::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        LazyConv1d::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        LazyConv1d::named_parameters(self)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        if let Some(d) = device {
            self.device = d;
        }
        if let Some(dt) = dtype {
            self.dtype = dt;
        }
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref mut conv) = *guard {
            conv.to_device_dtype(device, dtype)?;
        }
        Ok(())
    }
}

/// 2D convolution layer whose `in_channels` is inferred lazily on the first `forward(&x)`,
/// matching `torch.nn.LazyConv2d`.
pub struct LazyConv2d {
    pub out_channels: usize,
    pub kernel_size: [usize; 2],
    pub stride: [usize; 2],
    pub padding: [usize; 2],
    pub dilation: [usize; 2],
    pub groups: usize,
    pub bias: bool,
    seed: u64,
    device: Device,
    dtype: DType,
    training: bool,
    inner: Mutex<Option<Conv2d>>,
}

impl LazyConv2d {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        out_channels: usize,
        kernel_size: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
        dilation: [usize; 2],
        groups: usize,
        bias: bool,
        seed: u64,
        device: Device,
    ) -> FireResult<Self> {
        if out_channels == 0
            || kernel_size.contains(&0)
            || stride.contains(&0)
            || dilation.contains(&0)
            || groups == 0
        {
            return Err(FireError::InvalidArgument(
                "LazyConv2d out_channels, kernel_size, stride, dilation, and groups must be > 0"
                    .into(),
            ));
        }
        if !out_channels.is_multiple_of(groups) {
            return Err(FireError::InvalidArgument(format!(
                "LazyConv2d out_channels ({out_channels}) must be divisible by groups ({groups})"
            )));
        }
        Ok(Self {
            out_channels,
            kernel_size,
            stride,
            padding,
            dilation,
            groups,
            bias,
            seed,
            device,
            dtype: DType::F32,
            training: true,
            inner: Mutex::new(None),
        })
    }

    pub fn is_initialized(&self) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
    }

    pub fn in_channels(&self) -> Option<usize> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|c| c.weight.dims()[1] * c.groups)
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        if x.rank() != 4 {
            return Err(FireError::ShapeMismatch(format!(
                "LazyConv2d expects 4D [N, C_in, H, W] input, got {}",
                x.shape()
            )));
        }
        let layer = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if guard.is_none() {
                let in_channels = x.dims()[1];
                let mut conv = Conv2d::new(
                    in_channels,
                    self.out_channels,
                    self.kernel_size,
                    self.stride,
                    self.padding,
                    self.dilation,
                    self.groups,
                    self.bias,
                    self.seed,
                    self.device,
                )?;
                if self.dtype != DType::F32 {
                    conv.to_device_dtype(None, Some(self.dtype))?;
                }
                *guard = Some(conv);
            }
            guard
                .as_ref()
                .cloned()
                .ok_or_else(|| FireError::BackendError("LazyConv2d initialization failed".into()))?
        };
        layer.forward(x)
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, Conv2d::parameters)
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, Conv2d::named_parameters)
    }
}

impl Clone for LazyConv2d {
    fn clone(&self) -> Self {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Self {
            out_channels: self.out_channels,
            kernel_size: self.kernel_size,
            stride: self.stride,
            padding: self.padding,
            dilation: self.dilation,
            groups: self.groups,
            bias: self.bias,
            seed: self.seed,
            device: self.device,
            dtype: self.dtype,
            training: self.training,
            inner: Mutex::new(inner),
        }
    }
}

impl fmt::Debug for LazyConv2d {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LazyConv2d")
            .field("in_channels", &self.in_channels())
            .field("out_channels", &self.out_channels)
            .field("kernel_size", &self.kernel_size)
            .field("initialized", &self.is_initialized())
            .finish()
    }
}

impl Module for LazyConv2d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        LazyConv2d::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        LazyConv2d::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        LazyConv2d::named_parameters(self)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        if let Some(d) = device {
            self.device = d;
        }
        if let Some(dt) = dtype {
            self.dtype = dt;
        }
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref mut conv) = *guard {
            conv.to_device_dtype(device, dtype)?;
        }
        Ok(())
    }
}

/// 3D convolution layer whose `in_channels` is inferred lazily on the first `forward(&x)`,
/// matching `torch.nn.LazyConv3d`.
pub struct LazyConv3d {
    pub out_channels: usize,
    pub kernel_size: [usize; 3],
    pub stride: [usize; 3],
    pub padding: [usize; 3],
    pub dilation: [usize; 3],
    pub groups: usize,
    pub bias: bool,
    seed: u64,
    device: Device,
    dtype: DType,
    training: bool,
    inner: Mutex<Option<Conv3d>>,
}

impl LazyConv3d {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        out_channels: usize,
        kernel_size: [usize; 3],
        stride: [usize; 3],
        padding: [usize; 3],
        dilation: [usize; 3],
        groups: usize,
        bias: bool,
        seed: u64,
        device: Device,
    ) -> FireResult<Self> {
        if out_channels == 0
            || kernel_size.contains(&0)
            || stride.contains(&0)
            || dilation.contains(&0)
            || groups == 0
        {
            return Err(FireError::InvalidArgument(
                "LazyConv3d out_channels, kernel_size, stride, dilation, and groups must be > 0"
                    .into(),
            ));
        }
        if !out_channels.is_multiple_of(groups) {
            return Err(FireError::InvalidArgument(format!(
                "LazyConv3d out_channels ({out_channels}) must be divisible by groups ({groups})"
            )));
        }
        Ok(Self {
            out_channels,
            kernel_size,
            stride,
            padding,
            dilation,
            groups,
            bias,
            seed,
            device,
            dtype: DType::F32,
            training: true,
            inner: Mutex::new(None),
        })
    }

    pub fn is_initialized(&self) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
    }

    pub fn in_channels(&self) -> Option<usize> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|c| c.weight.dims()[1] * c.groups)
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        if x.rank() != 5 {
            return Err(FireError::ShapeMismatch(format!(
                "LazyConv3d expects 5D [N, C_in, D, H, W] input, got {}",
                x.shape()
            )));
        }
        let layer = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if guard.is_none() {
                let in_channels = x.dims()[1];
                let mut conv = Conv3d::new(
                    in_channels,
                    self.out_channels,
                    self.kernel_size,
                    self.stride,
                    self.padding,
                    self.dilation,
                    self.groups,
                    self.bias,
                    self.seed,
                    self.device,
                )?;
                conv.train(self.training);
                if self.dtype != DType::F32 {
                    conv.to_device_dtype(None, Some(self.dtype))?;
                }
                *guard = Some(conv);
            }
            guard
                .as_ref()
                .cloned()
                .ok_or_else(|| FireError::BackendError("LazyConv3d initialization failed".into()))?
        };
        layer.forward(x)
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, Conv3d::parameters)
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, Conv3d::named_parameters)
    }
}

impl Clone for LazyConv3d {
    fn clone(&self) -> Self {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Self {
            out_channels: self.out_channels,
            kernel_size: self.kernel_size,
            stride: self.stride,
            padding: self.padding,
            dilation: self.dilation,
            groups: self.groups,
            bias: self.bias,
            seed: self.seed,
            device: self.device,
            dtype: self.dtype,
            training: self.training,
            inner: Mutex::new(inner),
        }
    }
}

impl fmt::Debug for LazyConv3d {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LazyConv3d")
            .field("in_channels", &self.in_channels())
            .field("out_channels", &self.out_channels)
            .field("kernel_size", &self.kernel_size)
            .field("initialized", &self.is_initialized())
            .finish()
    }
}

impl Module for LazyConv3d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        LazyConv3d::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        LazyConv3d::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        LazyConv3d::named_parameters(self)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref mut conv) = *guard {
            conv.train(mode);
        }
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        if let Some(d) = device {
            self.device = d;
        }
        if let Some(dt) = dtype {
            self.dtype = dt;
        }
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref mut conv) = *guard {
            conv.to_device_dtype(device, dtype)?;
        }
        Ok(())
    }
}

/// 1D Batch Normalization layer whose `num_features` is inferred lazily on the first `forward(&x)`,
/// matching `torch.nn.LazyBatchNorm1d`.
pub struct LazyBatchNorm1d {
    pub eps: f32,
    pub momentum: f32,
    pub affine: bool,
    pub track_running_stats: bool,
    device: Device,
    dtype: DType,
    training: bool,
    inner: Mutex<Option<BatchNorm1d>>,
}

impl LazyBatchNorm1d {
    pub fn new(
        eps: f32,
        momentum: f32,
        affine: bool,
        track_running_stats: bool,
        device: Device,
    ) -> FireResult<Self> {
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "LazyBatchNorm1d eps must be finite and >= 0, got {eps}"
            )));
        }
        if !momentum.is_finite() || !(0.0..=1.0).contains(&momentum) {
            return Err(FireError::InvalidArgument(format!(
                "LazyBatchNorm1d momentum must be in [0.0, 1.0], got {momentum}"
            )));
        }
        Ok(Self {
            eps,
            momentum,
            affine,
            track_running_stats,
            device,
            dtype: DType::F32,
            training: true,
            inner: Mutex::new(None),
        })
    }

    pub fn is_initialized(&self) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
    }

    pub fn num_features(&self) -> Option<usize> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|bn| bn.num_features)
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        if x.rank() != 2 && x.rank() != 3 {
            return Err(FireError::ShapeMismatch(format!(
                "LazyBatchNorm1d expects 2D [N, C] or 3D [N, C, L] input, got {}",
                x.shape()
            )));
        }
        let layer = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if guard.is_none() {
                let num_features = x.dims()[1];
                let mut bn = BatchNorm1d::new(
                    num_features,
                    self.eps,
                    self.momentum,
                    self.affine,
                    self.track_running_stats,
                    self.device,
                )?;
                bn.train(self.training);
                if self.dtype != DType::F32 {
                    bn.to_device_dtype(None, Some(self.dtype))?;
                }
                *guard = Some(bn);
            }
            guard.as_ref().cloned().ok_or_else(|| {
                FireError::BackendError("LazyBatchNorm1d initialization failed".into())
            })?
        };
        layer.forward(x)
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, BatchNorm1d::parameters)
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, BatchNorm1d::named_parameters)
    }

    pub fn named_buffers(&self) -> Vec<(String, Tensor)> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, BatchNorm1d::named_buffers)
    }
}

impl Clone for LazyBatchNorm1d {
    fn clone(&self) -> Self {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Self {
            eps: self.eps,
            momentum: self.momentum,
            affine: self.affine,
            track_running_stats: self.track_running_stats,
            device: self.device,
            dtype: self.dtype,
            training: self.training,
            inner: Mutex::new(inner),
        }
    }
}

impl fmt::Debug for LazyBatchNorm1d {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LazyBatchNorm1d")
            .field("num_features", &self.num_features())
            .field("eps", &self.eps)
            .field("momentum", &self.momentum)
            .field("initialized", &self.is_initialized())
            .finish()
    }
}

impl Module for LazyBatchNorm1d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        LazyBatchNorm1d::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        LazyBatchNorm1d::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        LazyBatchNorm1d::named_parameters(self)
    }

    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        LazyBatchNorm1d::named_buffers(self)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref mut bn) = *guard {
            bn.train(mode);
        }
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        if let Some(d) = device {
            self.device = d;
        }
        if let Some(dt) = dtype {
            self.dtype = dt;
        }
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref mut bn) = *guard {
            bn.to_device_dtype(device, dtype)?;
        }
        Ok(())
    }
}

/// 2D Batch Normalization layer whose `num_features` is inferred lazily on the first `forward(&x)`,
/// matching `torch.nn.LazyBatchNorm2d`.
pub struct LazyBatchNorm2d {
    pub eps: f32,
    pub momentum: f32,
    device: Device,
    dtype: DType,
    training: bool,
    inner: Mutex<Option<BatchNorm2d>>,
}

impl LazyBatchNorm2d {
    pub fn new(eps: f32, momentum: f32, device: Device) -> FireResult<Self> {
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "LazyBatchNorm2d eps must be finite and >= 0, got {eps}"
            )));
        }
        if !momentum.is_finite() || !(0.0..=1.0).contains(&momentum) {
            return Err(FireError::InvalidArgument(format!(
                "LazyBatchNorm2d momentum must be in [0.0, 1.0], got {momentum}"
            )));
        }
        Ok(Self {
            eps,
            momentum,
            device,
            dtype: DType::F32,
            training: true,
            inner: Mutex::new(None),
        })
    }

    pub fn is_initialized(&self) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
    }

    pub fn num_features(&self) -> Option<usize> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(BatchNorm2d::num_features)
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        if x.rank() != 4 {
            return Err(FireError::ShapeMismatch(format!(
                "LazyBatchNorm2d expects 4D [N, C, H, W] input, got {}",
                x.shape()
            )));
        }
        let layer = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if guard.is_none() {
                let num_features = x.dims()[1];
                let mut bn = BatchNorm2d::new(num_features, self.eps, self.momentum, self.device)?;
                bn.train(self.training);
                if self.dtype != DType::F32 {
                    bn.to_device_dtype(None, Some(self.dtype))?;
                }
                *guard = Some(bn);
            }
            guard.as_ref().cloned().ok_or_else(|| {
                FireError::BackendError("LazyBatchNorm2d initialization failed".into())
            })?
        };
        layer.forward(x)
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, BatchNorm2d::parameters)
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, BatchNorm2d::named_parameters)
    }

    pub fn named_buffers(&self) -> Vec<(String, Tensor)> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, BatchNorm2d::named_buffers)
    }
}

impl Clone for LazyBatchNorm2d {
    fn clone(&self) -> Self {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Self {
            eps: self.eps,
            momentum: self.momentum,
            device: self.device,
            dtype: self.dtype,
            training: self.training,
            inner: Mutex::new(inner),
        }
    }
}

impl fmt::Debug for LazyBatchNorm2d {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LazyBatchNorm2d")
            .field("num_features", &self.num_features())
            .field("eps", &self.eps)
            .field("momentum", &self.momentum)
            .field("initialized", &self.is_initialized())
            .finish()
    }
}

impl Module for LazyBatchNorm2d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        LazyBatchNorm2d::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        LazyBatchNorm2d::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        LazyBatchNorm2d::named_parameters(self)
    }

    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        LazyBatchNorm2d::named_buffers(self)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref mut bn) = *guard {
            bn.train(mode);
        }
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        if let Some(d) = device {
            self.device = d;
        }
        if let Some(dt) = dtype {
            self.dtype = dt;
        }
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref mut bn) = *guard {
            bn.to_device_dtype(device, dtype)?;
        }
        Ok(())
    }
}

/// 3D Batch Normalization layer whose `num_features` is inferred lazily on the first `forward(&x)`,
/// matching `torch.nn.LazyBatchNorm3d`.
pub struct LazyBatchNorm3d {
    pub eps: f64,
    pub momentum: f64,
    pub affine: bool,
    pub track_running_stats: bool,
    device: Device,
    dtype: DType,
    training: bool,
    inner: Mutex<Option<BatchNorm3d>>,
}

impl LazyBatchNorm3d {
    pub fn new(
        eps: f64,
        momentum: f64,
        affine: bool,
        track_running_stats: bool,
        device: Device,
    ) -> FireResult<Self> {
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "LazyBatchNorm3d eps must be finite and >= 0, got {eps}"
            )));
        }
        if !momentum.is_finite() || !(0.0..=1.0).contains(&momentum) {
            return Err(FireError::InvalidArgument(format!(
                "LazyBatchNorm3d momentum must be in [0.0, 1.0], got {momentum}"
            )));
        }
        Ok(Self {
            eps,
            momentum,
            affine,
            track_running_stats,
            device,
            dtype: DType::F32,
            training: true,
            inner: Mutex::new(None),
        })
    }

    pub fn is_initialized(&self) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
    }

    pub fn num_features(&self) -> Option<usize> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|bn| bn.num_features)
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        if x.rank() != 5 {
            return Err(FireError::ShapeMismatch(format!(
                "LazyBatchNorm3d expects 5D [N, C, D, H, W] input, got {}",
                x.shape()
            )));
        }
        let layer = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if guard.is_none() {
                let num_features = x.dims()[1];
                let mut bn = BatchNorm3d::new(
                    num_features,
                    self.eps,
                    self.momentum,
                    self.affine,
                    self.track_running_stats,
                    self.device,
                )?;
                bn.train(self.training);
                if self.dtype != DType::F32 {
                    bn.to_device_dtype(None, Some(self.dtype))?;
                }
                *guard = Some(bn);
            }
            guard.as_ref().cloned().ok_or_else(|| {
                FireError::BackendError("LazyBatchNorm3d initialization failed".into())
            })?
        };
        layer.forward(x)
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, BatchNorm3d::parameters)
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, BatchNorm3d::named_parameters)
    }

    pub fn named_buffers(&self) -> Vec<(String, Tensor)> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, BatchNorm3d::named_buffers)
    }
}

impl Clone for LazyBatchNorm3d {
    fn clone(&self) -> Self {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Self {
            eps: self.eps,
            momentum: self.momentum,
            affine: self.affine,
            track_running_stats: self.track_running_stats,
            device: self.device,
            dtype: self.dtype,
            training: self.training,
            inner: Mutex::new(inner),
        }
    }
}

impl fmt::Debug for LazyBatchNorm3d {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LazyBatchNorm3d")
            .field("num_features", &self.num_features())
            .field("eps", &self.eps)
            .field("momentum", &self.momentum)
            .field("initialized", &self.is_initialized())
            .finish()
    }
}

impl Module for LazyBatchNorm3d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        LazyBatchNorm3d::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        LazyBatchNorm3d::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        LazyBatchNorm3d::named_parameters(self)
    }

    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        LazyBatchNorm3d::named_buffers(self)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref mut bn) = *guard {
            bn.train(mode);
        }
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        if let Some(d) = device {
            self.device = d;
        }
        if let Some(dt) = dtype {
            self.dtype = dt;
        }
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref mut bn) = *guard {
            bn.to_device_dtype(device, dtype)?;
        }
        Ok(())
    }
}

// ============================================================================
// PART 5: Padding Modules (1D / 2D / 3D)
// ============================================================================

fn pad_1d_constant(op: &str, x: &Tensor, padding: [usize; 2], value: f64) -> FireResult<Tensor> {
    if x.rank() != 2 && x.rank() != 3 {
        return Err(FireError::ShapeMismatch(format!(
            "{op} expects 2D [C, L] or 3D [N, C, L] input, got {}",
            x.shape()
        )));
    }
    let pad = [
        to_isize_checked(op, padding[0])?,
        to_isize_checked(op, padding[1])?,
    ];
    x.pad(&pad, value)
}

fn pad_2d_constant(op: &str, x: &Tensor, padding: [usize; 4], value: f64) -> FireResult<Tensor> {
    if x.rank() != 3 && x.rank() != 4 {
        return Err(FireError::ShapeMismatch(format!(
            "{op} expects 3D [C, H, W] or 4D [N, C, H, W] input, got {}",
            x.shape()
        )));
    }
    let pad = [
        to_isize_checked(op, padding[0])?,
        to_isize_checked(op, padding[1])?,
        to_isize_checked(op, padding[2])?,
        to_isize_checked(op, padding[3])?,
    ];
    x.pad(&pad, value)
}

fn pad_3d_checked(
    op: &str,
    x: &Tensor,
    padding: [usize; 6],
    mode: &str,
    value: f64,
) -> FireResult<Tensor> {
    let pad = [
        to_isize_checked(op, padding[0])?,
        to_isize_checked(op, padding[1])?,
        to_isize_checked(op, padding[2])?,
        to_isize_checked(op, padding[3])?,
        to_isize_checked(op, padding[4])?,
        to_isize_checked(op, padding[5])?,
    ];
    pad3d_mode(x, pad, mode, value)
}

/// 1D zero padding (`[left, right]`) matching `torch.nn.ZeroPad1d`.
#[derive(Debug, Clone)]
pub struct ZeroPad1d {
    pub padding: [usize; 2],
    training: bool,
}

impl ZeroPad1d {
    pub fn new(padding: [usize; 2]) -> Self {
        Self {
            padding,
            training: true,
        }
    }

    pub fn uniform(pad: usize) -> Self {
        Self::new([pad, pad])
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        pad_1d_constant("ZeroPad1d", x, self.padding, 0.0)
    }
}

impl Module for ZeroPad1d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        ZeroPad1d::forward(self, x)
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }
    fn train(&mut self, mode: bool) {
        self.training = mode;
    }
    fn is_training(&self) -> bool {
        self.training
    }
}

/// 2D zero padding (`[left, right, top, bottom]`) matching `torch.nn.ZeroPad2d`.
#[derive(Debug, Clone)]
pub struct ZeroPad2d {
    pub padding: [usize; 4],
    training: bool,
}

impl ZeroPad2d {
    pub fn new(padding: [usize; 4]) -> Self {
        Self {
            padding,
            training: true,
        }
    }

    pub fn uniform(pad: usize) -> Self {
        Self::new([pad, pad, pad, pad])
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        pad_2d_constant("ZeroPad2d", x, self.padding, 0.0)
    }
}

impl Module for ZeroPad2d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        ZeroPad2d::forward(self, x)
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }
    fn train(&mut self, mode: bool) {
        self.training = mode;
    }
    fn is_training(&self) -> bool {
        self.training
    }
}

/// 3D zero padding (`[left, right, top, bottom, front, back]`) matching `torch.nn.ZeroPad3d`.
#[derive(Debug, Clone)]
pub struct ZeroPad3d {
    pub padding: [usize; 6],
    training: bool,
}

impl ZeroPad3d {
    pub fn new(padding: [usize; 6]) -> Self {
        Self {
            padding,
            training: true,
        }
    }

    pub fn uniform(pad: usize) -> Self {
        Self::new([pad; 6])
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        pad_3d_checked("ZeroPad3d", x, self.padding, "constant", 0.0)
    }
}

impl Module for ZeroPad3d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        ZeroPad3d::forward(self, x)
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }
    fn train(&mut self, mode: bool) {
        self.training = mode;
    }
    fn is_training(&self) -> bool {
        self.training
    }
}

/// 1D constant-value padding (`[left, right]`) matching `torch.nn.ConstantPad1d`.
#[derive(Debug, Clone)]
pub struct ConstantPad1d {
    pub padding: [usize; 2],
    pub value: f64,
    training: bool,
}

impl ConstantPad1d {
    pub fn new(padding: [usize; 2], value: f64) -> Self {
        Self {
            padding,
            value,
            training: true,
        }
    }

    pub fn uniform(pad: usize, value: f64) -> Self {
        Self::new([pad, pad], value)
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        pad_1d_constant("ConstantPad1d", x, self.padding, self.value)
    }
}

impl Module for ConstantPad1d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        ConstantPad1d::forward(self, x)
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }
    fn train(&mut self, mode: bool) {
        self.training = mode;
    }
    fn is_training(&self) -> bool {
        self.training
    }
}

/// 2D constant-value padding (`[left, right, top, bottom]`) matching `torch.nn.ConstantPad2d`.
#[derive(Debug, Clone)]
pub struct ConstantPad2d {
    pub padding: [usize; 4],
    pub value: f64,
    training: bool,
}

impl ConstantPad2d {
    pub fn new(padding: [usize; 4], value: f64) -> Self {
        Self {
            padding,
            value,
            training: true,
        }
    }

    pub fn uniform(pad: usize, value: f64) -> Self {
        Self::new([pad, pad, pad, pad], value)
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        pad_2d_constant("ConstantPad2d", x, self.padding, self.value)
    }
}

impl Module for ConstantPad2d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        ConstantPad2d::forward(self, x)
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }
    fn train(&mut self, mode: bool) {
        self.training = mode;
    }
    fn is_training(&self) -> bool {
        self.training
    }
}

/// 3D constant-value padding (`[left, right, top, bottom, front, back]`) matching `torch.nn.ConstantPad3d`.
#[derive(Debug, Clone)]
pub struct ConstantPad3d {
    pub padding: [usize; 6],
    pub value: f64,
    training: bool,
}

impl ConstantPad3d {
    pub fn new(padding: [usize; 6], value: f64) -> Self {
        Self {
            padding,
            value,
            training: true,
        }
    }

    pub fn uniform(pad: usize, value: f64) -> Self {
        Self::new([pad; 6], value)
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        pad_3d_checked("ConstantPad3d", x, self.padding, "constant", self.value)
    }
}

impl Module for ConstantPad3d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        ConstantPad3d::forward(self, x)
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }
    fn train(&mut self, mode: bool) {
        self.training = mode;
    }
    fn is_training(&self) -> bool {
        self.training
    }
}

/// 3D reflection padding (`[left, right, top, bottom, front, back]`) matching `torch.nn.ReflectionPad3d`.
#[derive(Debug, Clone)]
pub struct ReflectionPad3d {
    pub padding: [usize; 6],
    training: bool,
}

impl ReflectionPad3d {
    pub fn new(padding: [usize; 6]) -> Self {
        Self {
            padding,
            training: true,
        }
    }

    pub fn uniform(pad: usize) -> Self {
        Self::new([pad; 6])
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        pad_3d_checked("ReflectionPad3d", x, self.padding, "reflect", 0.0)
    }
}

impl Module for ReflectionPad3d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        ReflectionPad3d::forward(self, x)
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }
    fn train(&mut self, mode: bool) {
        self.training = mode;
    }
    fn is_training(&self) -> bool {
        self.training
    }
}

/// 3D replication padding (`[left, right, top, bottom, front, back]`) matching `torch.nn.ReplicationPad3d`.
#[derive(Debug, Clone)]
pub struct ReplicationPad3d {
    pub padding: [usize; 6],
    training: bool,
}

impl ReplicationPad3d {
    pub fn new(padding: [usize; 6]) -> Self {
        Self {
            padding,
            training: true,
        }
    }

    pub fn uniform(pad: usize) -> Self {
        Self::new([pad; 6])
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        pad_3d_checked("ReplicationPad3d", x, self.padding, "replicate", 0.0)
    }
}

impl Module for ReplicationPad3d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        ReplicationPad3d::forward(self, x)
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }
    fn train(&mut self, mode: bool) {
        self.training = mode;
    }
    fn is_training(&self) -> bool {
        self.training
    }
}

/// 3D circular padding (`[left, right, top, bottom, front, back]`) matching `torch.nn.CircularPad3d`.
#[derive(Debug, Clone)]
pub struct CircularPad3d {
    pub padding: [usize; 6],
    training: bool,
}

impl CircularPad3d {
    pub fn new(padding: [usize; 6]) -> Self {
        Self {
            padding,
            training: true,
        }
    }

    pub fn uniform(pad: usize) -> Self {
        Self::new([pad; 6])
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        pad_3d_checked("CircularPad3d", x, self.padding, "circular", 0.0)
    }
}

impl Module for CircularPad3d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        CircularPad3d::forward(self, x)
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }
    fn train(&mut self, mode: bool) {
        self.training = mode;
    }
    fn is_training(&self) -> bool {
        self.training
    }
}

// ============================================================================
// PART 6: LP Pooling, Fractional Max Pooling, & Max Unpooling Modules
// ============================================================================

/// 1D `L_p` pooling module matching `torch.nn.LPPool1d`.
#[derive(Debug, Clone)]
pub struct LPPool1d {
    pub norm_type: f64,
    pub kernel_size: usize,
    pub stride: Option<usize>,
    pub ceil_mode: bool,
    training: bool,
}

impl LPPool1d {
    pub fn new(
        norm_type: f64,
        kernel_size: usize,
        stride: Option<usize>,
        ceil_mode: bool,
    ) -> FireResult<Self> {
        if norm_type.is_nan() || norm_type <= 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "LPPool1d requires norm_type > 0, got {norm_type}"
            )));
        }
        if kernel_size == 0 || stride == Some(0) {
            return Err(FireError::InvalidArgument(format!(
                "LPPool1d requires positive kernel_size ({kernel_size}) and stride ({stride:?})"
            )));
        }
        Ok(Self {
            norm_type,
            kernel_size,
            stride,
            ceil_mode,
            training: true,
        })
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        lp_pool1d(
            x,
            self.norm_type,
            self.kernel_size,
            self.stride,
            self.ceil_mode,
        )
    }
}

impl Module for LPPool1d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        LPPool1d::forward(self, x)
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }
    fn train(&mut self, mode: bool) {
        self.training = mode;
    }
    fn is_training(&self) -> bool {
        self.training
    }
}

/// 2D `L_p` pooling module matching `torch.nn.LPPool2d`.
#[derive(Debug, Clone)]
pub struct LPPool2d {
    pub norm_type: f64,
    pub kernel_size: [usize; 2],
    pub stride: Option<[usize; 2]>,
    pub ceil_mode: bool,
    training: bool,
}

impl LPPool2d {
    pub fn new(
        norm_type: f64,
        kernel_size: [usize; 2],
        stride: Option<[usize; 2]>,
        ceil_mode: bool,
    ) -> FireResult<Self> {
        if norm_type.is_nan() || norm_type <= 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "LPPool2d requires norm_type > 0, got {norm_type}"
            )));
        }
        if kernel_size.contains(&0) || stride.is_some_and(|s| s.contains(&0)) {
            return Err(FireError::InvalidArgument(format!(
                "LPPool2d requires positive kernel_size ({kernel_size:?}) and stride ({stride:?})"
            )));
        }
        Ok(Self {
            norm_type,
            kernel_size,
            stride,
            ceil_mode,
            training: true,
        })
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        lp_pool2d(
            x,
            self.norm_type,
            self.kernel_size,
            self.stride,
            self.ceil_mode,
        )
    }
}

impl Module for LPPool2d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        LPPool2d::forward(self, x)
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }
    fn train(&mut self, mode: bool) {
        self.training = mode;
    }
    fn is_training(&self) -> bool {
        self.training
    }
}

/// 3D `L_p` pooling module matching `torch.nn.LPPool3d`.
#[derive(Debug, Clone)]
pub struct LPPool3d {
    pub norm_type: f64,
    pub kernel_size: [usize; 3],
    pub stride: Option<[usize; 3]>,
    pub ceil_mode: bool,
    training: bool,
}

impl LPPool3d {
    pub fn new(
        norm_type: f64,
        kernel_size: [usize; 3],
        stride: Option<[usize; 3]>,
        ceil_mode: bool,
    ) -> FireResult<Self> {
        if norm_type.is_nan() || norm_type <= 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "LPPool3d requires norm_type > 0, got {norm_type}"
            )));
        }
        if kernel_size.contains(&0) || stride.is_some_and(|s| s.contains(&0)) {
            return Err(FireError::InvalidArgument(format!(
                "LPPool3d requires positive kernel_size ({kernel_size:?}) and stride ({stride:?})"
            )));
        }
        Ok(Self {
            norm_type,
            kernel_size,
            stride,
            ceil_mode,
            training: true,
        })
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        lp_pool3d(
            x,
            self.norm_type,
            self.kernel_size,
            self.stride,
            self.ceil_mode,
        )
    }
}

impl Module for LPPool3d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        LPPool3d::forward(self, x)
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }
    fn train(&mut self, mode: bool) {
        self.training = mode;
    }
    fn is_training(&self) -> bool {
        self.training
    }
}

/// 2D fractional max pooling module matching `torch.nn.FractionalMaxPool2d`.
pub struct FractionalMaxPool2d {
    pub kernel_size: [usize; 2],
    pub output_size: Option<[usize; 2]>,
    pub output_ratio: Option<[f64; 2]>,
    rng: Mutex<Generator>,
    training: bool,
}

impl FractionalMaxPool2d {
    /// Creates a `FractionalMaxPool2d` module targeting an explicit `output_size [H_out, W_out]`.
    pub fn new(kernel_size: [usize; 2], output_size: [usize; 2], seed: u64) -> FireResult<Self> {
        if kernel_size.contains(&0) || output_size.contains(&0) {
            return Err(FireError::InvalidArgument(format!(
                "FractionalMaxPool2d requires positive kernel_size ({kernel_size:?}) and output_size ({output_size:?})"
            )));
        }
        Ok(Self {
            kernel_size,
            output_size: Some(output_size),
            output_ratio: None,
            rng: Mutex::new(Generator::new(seed)),
            training: true,
        })
    }

    /// Creates a `FractionalMaxPool2d` module targeting fractional `output_ratio` in `(0.0, 1.0)`.
    pub fn with_output_ratio(
        kernel_size: [usize; 2],
        output_ratio: [f64; 2],
        seed: u64,
    ) -> FireResult<Self> {
        if kernel_size.contains(&0) {
            return Err(FireError::InvalidArgument(format!(
                "FractionalMaxPool2d requires positive kernel_size, got {kernel_size:?}"
            )));
        }
        for &r in &output_ratio {
            if !r.is_finite() || r <= 0.0 || r >= 1.0 {
                return Err(FireError::InvalidArgument(format!(
                    "FractionalMaxPool2d output_ratio entries must be in (0.0, 1.0), got {output_ratio:?}"
                )));
            }
        }
        Ok(Self {
            kernel_size,
            output_size: None,
            output_ratio: Some(output_ratio),
            rng: Mutex::new(Generator::new(seed)),
            training: true,
        })
    }

    fn resolve_output_size(&self, x: &Tensor) -> FireResult<[usize; 2]> {
        if let Some(sz) = self.output_size {
            return Ok(sz);
        }
        if x.rank() != 3 && x.rank() != 4 {
            return Err(FireError::ShapeMismatch(format!(
                "FractionalMaxPool2d expects 3D or 4D input, got {}",
                x.shape()
            )));
        }
        let r = self.output_ratio.ok_or_else(|| {
            FireError::InvalidArgument(
                "FractionalMaxPool2d requires output_size or output_ratio".into(),
            )
        })?;
        let h = x.dims()[x.rank() - 2];
        let w = x.dims()[x.rank() - 1];
        Ok([
            ((h as f64) * r[0]).floor() as usize,
            ((w as f64) * r[1]).floor() as usize,
        ])
    }

    pub fn forward_with_indices(&self, x: &Tensor) -> FireResult<(Tensor, Tensor)> {
        let out_sz = self.resolve_output_size(x)?;
        let mut guard = self.rng.lock().unwrap_or_else(|e| e.into_inner());
        fractional_max_pool2d_with_gen(x, self.kernel_size, out_sz, None, Some(&mut *guard))
    }

    pub fn forward_with_samples(
        &self,
        x: &Tensor,
        random_samples: &Tensor,
    ) -> FireResult<(Tensor, Tensor)> {
        let out_sz = self.resolve_output_size(x)?;
        fractional_max_pool2d(x, self.kernel_size, out_sz, Some(random_samples))
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Ok(self.forward_with_indices(x)?.0)
    }
}

impl Clone for FractionalMaxPool2d {
    fn clone(&self) -> Self {
        let gen = self.rng.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Self {
            kernel_size: self.kernel_size,
            output_size: self.output_size,
            output_ratio: self.output_ratio,
            rng: Mutex::new(gen),
            training: self.training,
        }
    }
}

impl fmt::Debug for FractionalMaxPool2d {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FractionalMaxPool2d")
            .field("kernel_size", &self.kernel_size)
            .field("output_size", &self.output_size)
            .field("output_ratio", &self.output_ratio)
            .field("training", &self.training)
            .finish()
    }
}

impl Module for FractionalMaxPool2d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        FractionalMaxPool2d::forward(self, x)
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }
    fn train(&mut self, mode: bool) {
        self.training = mode;
    }
    fn is_training(&self) -> bool {
        self.training
    }
}

/// 3D fractional max pooling module matching `torch.nn.FractionalMaxPool3d`.
pub struct FractionalMaxPool3d {
    pub kernel_size: [usize; 3],
    pub output_size: Option<[usize; 3]>,
    pub output_ratio: Option<[f64; 3]>,
    rng: Mutex<Generator>,
    training: bool,
}

impl FractionalMaxPool3d {
    /// Creates a `FractionalMaxPool3d` module targeting an explicit `output_size [D_out, H_out, W_out]`.
    pub fn new(kernel_size: [usize; 3], output_size: [usize; 3], seed: u64) -> FireResult<Self> {
        if kernel_size.contains(&0) || output_size.contains(&0) {
            return Err(FireError::InvalidArgument(format!(
                "FractionalMaxPool3d requires positive kernel_size ({kernel_size:?}) and output_size ({output_size:?})"
            )));
        }
        Ok(Self {
            kernel_size,
            output_size: Some(output_size),
            output_ratio: None,
            rng: Mutex::new(Generator::new(seed)),
            training: true,
        })
    }

    /// Creates a `FractionalMaxPool3d` module targeting fractional `output_ratio` in `(0.0, 1.0)`.
    pub fn with_output_ratio(
        kernel_size: [usize; 3],
        output_ratio: [f64; 3],
        seed: u64,
    ) -> FireResult<Self> {
        if kernel_size.contains(&0) {
            return Err(FireError::InvalidArgument(format!(
                "FractionalMaxPool3d requires positive kernel_size, got {kernel_size:?}"
            )));
        }
        for &r in &output_ratio {
            if !r.is_finite() || r <= 0.0 || r >= 1.0 {
                return Err(FireError::InvalidArgument(format!(
                    "FractionalMaxPool3d output_ratio entries must be in (0.0, 1.0), got {output_ratio:?}"
                )));
            }
        }
        Ok(Self {
            kernel_size,
            output_size: None,
            output_ratio: Some(output_ratio),
            rng: Mutex::new(Generator::new(seed)),
            training: true,
        })
    }

    fn resolve_output_size(&self, x: &Tensor) -> FireResult<[usize; 3]> {
        if let Some(sz) = self.output_size {
            return Ok(sz);
        }
        if x.rank() != 4 && x.rank() != 5 {
            return Err(FireError::ShapeMismatch(format!(
                "FractionalMaxPool3d expects 4D or 5D input, got {}",
                x.shape()
            )));
        }
        let r = self.output_ratio.ok_or_else(|| {
            FireError::InvalidArgument(
                "FractionalMaxPool3d requires output_size or output_ratio".into(),
            )
        })?;
        let d = x.dims()[x.rank() - 3];
        let h = x.dims()[x.rank() - 2];
        let w = x.dims()[x.rank() - 1];
        Ok([
            ((d as f64) * r[0]).floor() as usize,
            ((h as f64) * r[1]).floor() as usize,
            ((w as f64) * r[2]).floor() as usize,
        ])
    }

    pub fn forward_with_indices(&self, x: &Tensor) -> FireResult<(Tensor, Tensor)> {
        let out_sz = self.resolve_output_size(x)?;
        let mut guard = self.rng.lock().unwrap_or_else(|e| e.into_inner());
        fractional_max_pool3d_with_gen(x, self.kernel_size, out_sz, None, Some(&mut *guard))
    }

    pub fn forward_with_samples(
        &self,
        x: &Tensor,
        random_samples: &Tensor,
    ) -> FireResult<(Tensor, Tensor)> {
        let out_sz = self.resolve_output_size(x)?;
        fractional_max_pool3d(x, self.kernel_size, out_sz, Some(random_samples))
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Ok(self.forward_with_indices(x)?.0)
    }
}

impl Clone for FractionalMaxPool3d {
    fn clone(&self) -> Self {
        let gen = self.rng.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Self {
            kernel_size: self.kernel_size,
            output_size: self.output_size,
            output_ratio: self.output_ratio,
            rng: Mutex::new(gen),
            training: self.training,
        }
    }
}

impl fmt::Debug for FractionalMaxPool3d {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FractionalMaxPool3d")
            .field("kernel_size", &self.kernel_size)
            .field("output_size", &self.output_size)
            .field("output_ratio", &self.output_ratio)
            .field("training", &self.training)
            .finish()
    }
}

impl Module for FractionalMaxPool3d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        FractionalMaxPool3d::forward(self, x)
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }
    fn train(&mut self, mode: bool) {
        self.training = mode;
    }
    fn is_training(&self) -> bool {
        self.training
    }
}

/// 1D partial inverse of `MaxPool1d` matching `torch.nn.MaxUnpool1d`.
#[derive(Debug, Clone)]
pub struct MaxUnpool1d {
    pub kernel_size: usize,
    pub stride: Option<usize>,
    pub padding: usize,
    training: bool,
}

impl MaxUnpool1d {
    pub fn new(kernel_size: usize, stride: Option<usize>, padding: usize) -> FireResult<Self> {
        if kernel_size == 0 || stride == Some(0) {
            return Err(FireError::InvalidArgument(format!(
                "MaxUnpool1d requires positive kernel_size ({kernel_size}) and stride ({stride:?})"
            )));
        }
        Ok(Self {
            kernel_size,
            stride,
            padding,
            training: true,
        })
    }

    pub fn forward(
        &self,
        x: &Tensor,
        indices: &Tensor,
        output_size: Option<usize>,
    ) -> FireResult<Tensor> {
        max_unpool1d(
            x,
            indices,
            self.kernel_size,
            self.stride,
            self.padding,
            output_size,
        )
    }
}

impl Module for MaxUnpool1d {
    fn forward(&self, _x: &Tensor) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "MaxUnpool1d requires (input, indices, output_size); call MaxUnpool1d::forward(&input, &indices, output_size)".into(),
        ))
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }
    fn train(&mut self, mode: bool) {
        self.training = mode;
    }
    fn is_training(&self) -> bool {
        self.training
    }
}

/// 3D partial inverse of `MaxPool3d` matching `torch.nn.MaxUnpool3d`.
#[derive(Debug, Clone)]
pub struct MaxUnpool3d {
    pub kernel_size: [usize; 3],
    pub stride: Option<[usize; 3]>,
    pub padding: [usize; 3],
    training: bool,
}

impl MaxUnpool3d {
    pub fn new(
        kernel_size: [usize; 3],
        stride: Option<[usize; 3]>,
        padding: [usize; 3],
    ) -> FireResult<Self> {
        if kernel_size.contains(&0) || stride.is_some_and(|s| s.contains(&0)) {
            return Err(FireError::InvalidArgument(format!(
                "MaxUnpool3d requires positive kernel_size ({kernel_size:?}) and stride ({stride:?})"
            )));
        }
        Ok(Self {
            kernel_size,
            stride,
            padding,
            training: true,
        })
    }

    pub fn forward(
        &self,
        x: &Tensor,
        indices: &Tensor,
        output_size: Option<[usize; 3]>,
    ) -> FireResult<Tensor> {
        max_unpool3d(
            x,
            indices,
            self.kernel_size,
            self.stride,
            self.padding,
            output_size,
        )
    }
}

impl Module for MaxUnpool3d {
    fn forward(&self, _x: &Tensor) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "MaxUnpool3d requires (input, indices, output_size); call MaxUnpool3d::forward(&input, &indices, output_size)".into(),
        ))
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }
    fn train(&mut self, mode: bool) {
        self.training = mode;
    }
    fn is_training(&self) -> bool {
        self.training
    }
}

// ============================================================================
// PART 7: Margin & Distance Loss Modules
// ============================================================================

/// Multi-class margin loss module matching `torch.nn.MultiMarginLoss`.
#[derive(Debug, Clone)]
pub struct MultiMarginLoss {
    pub p: usize,
    pub margin: f64,
    pub weight: Option<Tensor>,
    pub reduction: ReductionMode,
    training: bool,
}

impl MultiMarginLoss {
    pub fn new(
        p: usize,
        margin: f64,
        weight: Option<Tensor>,
        reduction: ReductionMode,
    ) -> FireResult<Self> {
        if p != 1 && p != 2 {
            return Err(FireError::InvalidArgument(format!(
                "MultiMarginLoss only supports p=1 or p=2, got {p}"
            )));
        }
        if !margin.is_finite() {
            return Err(FireError::InvalidArgument(format!(
                "MultiMarginLoss margin must be finite, got {margin}"
            )));
        }
        if let Some(ref w) = weight {
            validate_float_single("MultiMarginLoss weight", w)?;
            if w.rank() != 1 || w.dims()[0] == 0 {
                return Err(FireError::ShapeMismatch(format!(
                    "MultiMarginLoss weight must be non-empty 1D [C], got {}",
                    w.shape()
                )));
            }
        }
        Ok(Self {
            p,
            margin,
            weight: weight.map(|t| t.detach()),
            reduction,
            training: true,
        })
    }

    pub fn forward(&self, input: &Tensor, target: &Tensor) -> FireResult<Tensor> {
        multi_margin_loss(
            input,
            target,
            self.p,
            self.margin,
            self.weight.as_ref(),
            self.reduction,
        )
    }
}

impl Default for MultiMarginLoss {
    fn default() -> Self {
        Self {
            p: 1,
            margin: 1.0,
            weight: None,
            reduction: ReductionMode::Mean,
            training: true,
        }
    }
}

impl Module for MultiMarginLoss {
    fn forward(&self, _x: &Tensor) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "MultiMarginLoss requires (input, target); call MultiMarginLoss::forward(&input, &target)".into(),
        ))
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }
    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        match &self.weight {
            Some(w) => vec![("weight".to_string(), w.clone())],
            None => Vec::new(),
        }
    }
    fn train(&mut self, mode: bool) {
        self.training = mode;
    }
    fn is_training(&self) -> bool {
        self.training
    }
    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        if let Some(ref w) = self.weight {
            self.weight = Some(convert_tensor(w, device, dtype, false)?);
        }
        Ok(())
    }
}

/// Multi-label hinge margin loss module matching `torch.nn.MultiLabelMarginLoss`.
#[derive(Debug, Clone)]
pub struct MultiLabelMarginLoss {
    pub reduction: ReductionMode,
    training: bool,
}

impl MultiLabelMarginLoss {
    pub fn new(reduction: ReductionMode) -> Self {
        Self {
            reduction,
            training: true,
        }
    }

    pub fn forward(&self, input: &Tensor, target: &Tensor) -> FireResult<Tensor> {
        multilabel_margin_loss(input, target, self.reduction)
    }
}

impl Default for MultiLabelMarginLoss {
    fn default() -> Self {
        Self::new(ReductionMode::Mean)
    }
}

impl Module for MultiLabelMarginLoss {
    fn forward(&self, _x: &Tensor) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "MultiLabelMarginLoss requires (input, target); call MultiLabelMarginLoss::forward(&input, &target)".into(),
        ))
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }
    fn train(&mut self, mode: bool) {
        self.training = mode;
    }
    fn is_training(&self) -> bool {
        self.training
    }
}

/// Multi-label soft margin loss module matching `torch.nn.MultiLabelSoftMarginLoss`.
#[derive(Debug, Clone)]
pub struct MultiLabelSoftMarginLoss {
    pub weight: Option<Tensor>,
    pub reduction: ReductionMode,
    training: bool,
}

impl MultiLabelSoftMarginLoss {
    pub fn new(weight: Option<Tensor>, reduction: ReductionMode) -> FireResult<Self> {
        if let Some(ref w) = weight {
            validate_float_single("MultiLabelSoftMarginLoss weight", w)?;
        }
        Ok(Self {
            weight: weight.map(|t| t.detach()),
            reduction,
            training: true,
        })
    }

    pub fn forward(&self, input: &Tensor, target: &Tensor) -> FireResult<Tensor> {
        multilabel_soft_margin_loss(input, target, self.weight.as_ref(), self.reduction)
    }
}

impl Default for MultiLabelSoftMarginLoss {
    fn default() -> Self {
        Self {
            weight: None,
            reduction: ReductionMode::Mean,
            training: true,
        }
    }
}

impl Module for MultiLabelSoftMarginLoss {
    fn forward(&self, _x: &Tensor) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "MultiLabelSoftMarginLoss requires (input, target); call MultiLabelSoftMarginLoss::forward(&input, &target)".into(),
        ))
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }
    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        match &self.weight {
            Some(w) => vec![("weight".to_string(), w.clone())],
            None => Vec::new(),
        }
    }
    fn train(&mut self, mode: bool) {
        self.training = mode;
    }
    fn is_training(&self) -> bool {
        self.training
    }
    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        if let Some(ref w) = self.weight {
            self.weight = Some(convert_tensor(w, device, dtype, false)?);
        }
        Ok(())
    }
}

/// Soft margin logistic loss module matching `torch.nn.SoftMarginLoss`.
#[derive(Debug, Clone)]
pub struct SoftMarginLoss {
    pub reduction: ReductionMode,
    training: bool,
}

impl SoftMarginLoss {
    pub fn new(reduction: ReductionMode) -> Self {
        Self {
            reduction,
            training: true,
        }
    }

    pub fn forward(&self, input: &Tensor, target: &Tensor) -> FireResult<Tensor> {
        soft_margin_loss(input, target, self.reduction)
    }
}

impl Default for SoftMarginLoss {
    fn default() -> Self {
        Self::new(ReductionMode::Mean)
    }
}

impl Module for SoftMarginLoss {
    fn forward(&self, _x: &Tensor) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "SoftMarginLoss requires (input, target); call SoftMarginLoss::forward(&input, &target)".into(),
        ))
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }
    fn train(&mut self, mode: bool) {
        self.training = mode;
    }
    fn is_training(&self) -> bool {
        self.training
    }
}

/// Shared custom differentiable distance callback for [`TripletMarginWithDistanceLoss`].
pub type DistanceFn = Arc<dyn Fn(&Tensor, &Tensor) -> FireResult<Tensor> + Send + Sync>;

/// Triplet margin loss module accepting an arbitrary differentiable distance function,
/// matching `torch.nn.TripletMarginWithDistanceLoss`.
#[derive(Clone)]
pub struct TripletMarginWithDistanceLoss {
    pub distance_fn: Option<DistanceFn>,
    pub margin: f64,
    pub swap: bool,
    pub reduction: ReductionMode,
    training: bool,
}

impl TripletMarginWithDistanceLoss {
    /// Creates a `TripletMarginWithDistanceLoss` module (`distance_fn == None` uses pairwise L2).
    pub fn new(
        distance_fn: Option<DistanceFn>,
        margin: f64,
        swap: bool,
        reduction: ReductionMode,
    ) -> FireResult<Self> {
        if !margin.is_finite() || margin < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "TripletMarginWithDistanceLoss margin must be finite and >= 0, got {margin}"
            )));
        }
        Ok(Self {
            distance_fn,
            margin,
            swap,
            reduction,
            training: true,
        })
    }

    /// Creates a `TripletMarginWithDistanceLoss` module wrapping a custom distance closure.
    pub fn with_fn<F>(
        distance_fn: F,
        margin: f64,
        swap: bool,
        reduction: ReductionMode,
    ) -> FireResult<Self>
    where
        F: Fn(&Tensor, &Tensor) -> FireResult<Tensor> + Send + Sync + 'static,
    {
        Self::new(Some(Arc::new(distance_fn)), margin, swap, reduction)
    }

    pub fn forward(
        &self,
        anchor: &Tensor,
        positive: &Tensor,
        negative: &Tensor,
    ) -> FireResult<Tensor> {
        match &self.distance_fn {
            Some(f) => {
                let cb = |a: &Tensor, b: &Tensor| f(a, b);
                let cb_ref: &dyn Fn(&Tensor, &Tensor) -> FireResult<Tensor> = &cb;
                triplet_margin_with_distance_loss(
                    anchor,
                    positive,
                    negative,
                    Some(cb_ref),
                    self.margin,
                    self.swap,
                    self.reduction,
                )
            }
            None => triplet_margin_with_distance_loss(
                anchor,
                positive,
                negative,
                None,
                self.margin,
                self.swap,
                self.reduction,
            ),
        }
    }
}

impl Default for TripletMarginWithDistanceLoss {
    fn default() -> Self {
        Self {
            distance_fn: None,
            margin: 1.0,
            swap: false,
            reduction: ReductionMode::Mean,
            training: true,
        }
    }
}

impl fmt::Debug for TripletMarginWithDistanceLoss {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TripletMarginWithDistanceLoss")
            .field("has_custom_distance_fn", &self.distance_fn.is_some())
            .field("margin", &self.margin)
            .field("swap", &self.swap)
            .field("reduction", &self.reduction)
            .field("training", &self.training)
            .finish()
    }
}

impl Module for TripletMarginWithDistanceLoss {
    fn forward(&self, _x: &Tensor) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "TripletMarginWithDistanceLoss requires (anchor, positive, negative); call TripletMarginWithDistanceLoss::forward(&anchor, &positive, &negative)".into(),
        ))
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }
    fn train(&mut self, mode: bool) {
        self.training = mode;
    }
    fn is_training(&self) -> bool {
        self.training
    }
}

// ============================================================================
// Unit Tests (Forward, Backward, Lazy Materialization, & PyTorch 2.14.1 Parity)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(label: &str, got: &[f64], expected: &[f64], tol: f64) {
        assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
        for (i, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
            assert!(
                (g - e).abs() <= tol,
                "{label}[{i}]: got {g}, expected {e} (diff={}, tol={tol})",
                (g - e).abs()
            );
        }
    }

    #[test]
    fn activations_and_shrinkages_forward_and_backward() -> FireResult<()> {
        let x = Tensor::from_f64(&[-2.0, -0.3, 0.2, 1.5, 8.0], &[5], Device::Cpu)?
            .with_requires_grad(true);
        let y = relu6(&x)?;
        assert_close("relu6", &y.to_f64_vec()?, &[0.0, 0.0, 0.2, 1.5, 6.0], 1e-12);
        y.sum_dims(&[], false)?.backward()?;
        let gx = x
            .grad()
            .ok_or_else(|| FireError::BackendError("missing grad".into()))?;
        assert_close(
            "relu6 grad",
            &gx.to_f64_vec()?,
            &[0.0, 0.0, 1.0, 1.0, 0.0],
            1e-12,
        );

        let x2 =
            Tensor::from_f64(&[-2.0, -0.5, 0.3, 1.5], &[4], Device::Cpu)?.with_requires_grad(true);
        let hs = hardshrink(&x2, 0.5)?;
        assert_close(
            "hardshrink",
            &hs.to_f64_vec()?,
            &[-2.0, 0.0, 0.0, 1.5],
            1e-12,
        );
        hs.sum_dims(&[], false)?.backward()?;
        let gx2 = x2
            .grad()
            .ok_or_else(|| FireError::BackendError("missing grad".into()))?;
        assert_close(
            "hardshrink grad",
            &gx2.to_f64_vec()?,
            &[1.0, 0.0, 0.0, 1.0],
            1e-12,
        );

        let x3 =
            Tensor::from_f64(&[-2.0, -0.5, 0.3, 1.5], &[4], Device::Cpu)?.with_requires_grad(true);
        let ss = softshrink(&x3, 0.5)?;
        assert_close(
            "softshrink",
            &ss.to_f64_vec()?,
            &[-1.5, 0.0, 0.0, 1.0],
            1e-12,
        );
        ss.sum_dims(&[], false)?.backward()?;
        let gx3 = x3
            .grad()
            .ok_or_else(|| FireError::BackendError("missing grad".into()))?;
        assert_close(
            "softshrink grad",
            &gx3.to_f64_vec()?,
            &[1.0, 0.0, 0.0, 1.0],
            1e-12,
        );

        let x4 = Tensor::from_f64(&[-1.0, 0.0, 2.0], &[3], Device::Cpu)?.with_requires_grad(true);
        let rr_eval = rrelu(&x4, 0.1, 0.3, false, None)?;
        assert_close(
            "rrelu eval",
            &rr_eval.to_f64_vec()?,
            &[-0.2, 0.0, 2.0],
            1e-12,
        );
        let th = threshold(&x4, 0.0, -5.0)?;
        assert_close("threshold", &th.to_f64_vec()?, &[-5.0, -5.0, 2.0], 1e-12);
        let sm = softmin(&x4, 0)?;
        let sm_ref = x4.neg()?.softmax(0)?;
        assert_close("softmin", &sm.to_f64_vec()?, &sm_ref.to_f64_vec()?, 1e-12);
        Ok(())
    }

    #[test]
    fn lazy_modules_materialize_on_first_forward() -> FireResult<()> {
        let lin = LazyLinear::new(4, true, 42, Device::Cpu)?;
        assert!(!lin.is_initialized());
        assert!(lin.parameters().is_empty());

        let x = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], Device::Cpu)?
            .with_requires_grad(true);
        let y = lin.forward(&x)?;
        assert!(lin.is_initialized());
        assert_eq!(lin.in_features(), Some(3));
        assert_eq!(y.dims(), &[2, 4]);
        assert_eq!(lin.parameters().len(), 2);

        let bn = LazyBatchNorm2d::new(1e-5, 0.1, Device::Cpu)?;
        let img = Tensor::deterministic_sin(&[2, 3, 4, 4], 1.0, 1.0, Device::Cpu)?;
        let out_bn = bn.forward(&img)?;
        assert!(bn.is_initialized());
        assert_eq!(bn.num_features(), Some(3));
        assert_eq!(out_bn.dims(), &[2, 3, 4, 4]);
        Ok(())
    }

    #[test]
    fn lp_pool_fractional_pool_unpool_and_pad3d() -> FireResult<()> {
        // LPPool1d with ceil_mode=true matches PyTorch 2.14.1 partial-window border scaling:
        // [1, 2, 3], k=2, s=2, p=2 -> [sqrt(1+4), sqrt(2 * 3^2)] = [sqrt(5), sqrt(18)]
        let x =
            Tensor::from_f64(&[1.0, 2.0, 3.0], &[1, 1, 3], Device::Cpu)?.with_requires_grad(true);
        let y = lp_pool1d(&x, 2.0, 2, Some(2), true)?;
        assert_close(
            "lp_pool1d",
            &y.to_f64_vec()?,
            &[5.0_f64.sqrt(), 18.0_f64.sqrt()],
            1e-12,
        );
        y.sum_dims(&[], false)?.backward()?;
        let gx = x
            .grad()
            .ok_or_else(|| FireError::BackendError("missing grad".into()))?;
        assert_close(
            "lp_pool1d grad",
            &gx.to_f64_vec()?,
            &[1.0 / 5.0_f64.sqrt(), 2.0 / 5.0_f64.sqrt(), 2.0_f64.sqrt()],
            1e-12,
        );

        // FractionalMaxPool2d with deterministic random_samples + backward
        let img = Tensor::from_f64(
            &(1..=16).map(|v| v as f64).collect::<Vec<_>>(),
            &[1, 1, 4, 4],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        let samples = Tensor::from_f64(&[0.5, 0.5], &[1, 1, 2], Device::Cpu)?;
        let (f_out, f_idx) = fractional_max_pool2d(&img, [2, 2], [2, 2], Some(&samples))?;
        assert_eq!(f_out.dims(), &[1, 1, 2, 2]);
        assert_eq!(f_idx.dims(), &[1, 1, 2, 2]);
        f_out.sum_dims(&[], false)?.backward()?;
        let g_img = img
            .grad()
            .ok_or_else(|| FireError::BackendError("missing grad".into()))?;
        let sum_g: f64 = g_img.to_f64_vec()?.iter().sum();
        assert!((sum_g - 4.0).abs() < 1e-12);

        // MaxUnpool1d round-trip + gather backward
        let u_in =
            Tensor::from_f64(&[10.0, 20.0], &[1, 1, 2], Device::Cpu)?.with_requires_grad(true);
        let u_idx = Tensor::from_i64(&[1, 3], &[1, 1, 2], Device::Cpu)?;
        let unpooled = max_unpool1d(&u_in, &u_idx, 2, Some(2), 0, Some(4))?;
        assert_close(
            "max_unpool1d",
            &unpooled.to_f64_vec()?,
            &[0.0, 10.0, 0.0, 20.0],
            1e-12,
        );
        let w = Tensor::from_f64(&[1.0, 2.0, 3.0, 4.0], &[1, 1, 4], Device::Cpu)?;
        unpooled.mul(&w)?.sum_dims(&[], false)?.backward()?;
        let gu = u_in
            .grad()
            .ok_or_else(|| FireError::BackendError("missing grad".into()))?;
        assert_close("max_unpool1d grad", &gu.to_f64_vec()?, &[2.0, 4.0], 1e-12);

        // pad3d_mode reflect + backward
        let vol = Tensor::from_f64(
            &(0..8).map(|v| v as f64).collect::<Vec<_>>(),
            &[1, 1, 2, 2, 2],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        let padded = pad3d_mode(&vol, [1, 1, 1, 1, 1, 1], "reflect", 0.0)?;
        assert_eq!(padded.dims(), &[1, 1, 4, 4, 4]);
        padded.sum_dims(&[], false)?.backward()?;
        assert!(vol.grad().is_some());
        Ok(())
    }

    #[test]
    fn margin_and_triplet_distance_losses_parity() -> FireResult<()> {
        // soft_margin_loss
        let x = Tensor::from_f64(&[0.5, -0.5], &[2], Device::Cpu)?.with_requires_grad(true);
        let y = Tensor::from_f64(&[1.0, -1.0], &[2], Device::Cpu)?;
        let sml = soft_margin_loss(&x, &y, ReductionMode::Mean)?;
        let expected_sml = (1.0 + (-0.5_f64).exp()).ln();
        assert_close("soft_margin", &sml.to_f64_vec()?, &[expected_sml], 1e-12);

        // multi_margin_loss
        let logits =
            Tensor::from_f64(&[0.1, 0.2, 0.4, 0.8], &[1, 4], Device::Cpu)?.with_requires_grad(true);
        let tgt = Tensor::from_i64(&[3], &[1], Device::Cpu)?;
        let mml = multi_margin_loss(&logits, &tgt, 1, 1.0, None, ReductionMode::Mean)?;
        let exp_mml = ((1.0 - 0.8 + 0.1) + (1.0 - 0.8 + 0.2) + (1.0 - 0.8 + 0.4)) / 4.0;
        assert_close("multi_margin", &mml.to_f64_vec()?, &[exp_mml], 1e-12);
        mml.backward()?;
        assert!(logits.grad().is_some());

        // multilabel_margin_loss
        let ml_x =
            Tensor::from_f64(&[0.1, 0.2, 0.4, 0.8], &[1, 4], Device::Cpu)?.with_requires_grad(true);
        let ml_t = Tensor::from_i64(&[3, 0, -1, 1], &[1, 4], Device::Cpu)?;
        let ml_loss = multilabel_margin_loss(&ml_x, &ml_t, ReductionMode::Mean)?;
        // Positive targets: {3 (0.8), 0 (0.1)}; non-targets: {1 (0.2), 2 (0.4)}
        let exp_ml =
            ((1.0 - (0.8 - 0.2)) + (1.0 - (0.8 - 0.4)) + (1.0 - (0.1 - 0.2)) + (1.0 - (0.1 - 0.4)))
                / 4.0;
        assert_close(
            "multilabel_margin",
            &ml_loss.to_f64_vec()?,
            &[exp_ml],
            1e-12,
        );
        ml_loss.backward()?;
        let gml = ml_x
            .grad()
            .ok_or_else(|| FireError::BackendError("missing grad".into()))?;
        // Each positive class appeared in 2 active terms (-2/4 = -0.5); each non-target in 2 (+2/4 = +0.5)
        assert_close(
            "multilabel_margin grad",
            &gml.to_f64_vec()?,
            &[-0.5, 0.5, 0.5, -0.5],
            1e-12,
        );

        // triplet_margin_with_distance_loss with custom L1 distance and swap=true
        let a = Tensor::from_f64(&[0.0, 0.0], &[1, 2], Device::Cpu)?.with_requires_grad(true);
        let p = Tensor::from_f64(&[1.0, 0.0], &[1, 2], Device::Cpu)?;
        let n = Tensor::from_f64(&[1.2, 0.0], &[1, 2], Device::Cpu)?;
        let l1_dist: &dyn Fn(&Tensor, &Tensor) -> FireResult<Tensor> =
            &|u: &Tensor, v: &Tensor| u.sub(v)?.abs()?.sum_dim(-1, false);
        let tloss = triplet_margin_with_distance_loss(
            &a,
            &p,
            &n,
            Some(l1_dist),
            1.0,
            true,
            ReductionMode::Mean,
        )?;
        // d(a,p)=1.0, d(a,n)=1.2, d(p,n)=0.2 -> swap picks min(1.2, 0.2) = 0.2 -> 1.0 - 0.2 + 1.0 = 1.8
        assert_close("triplet custom swap", &tloss.to_f64_vec()?, &[1.8], 1e-12);
        Ok(())
    }

    #[test]
    fn lp_pool_1d_2d_3d_ceil_mode_and_negative_inputs_pytorch_parity() -> FireResult<()> {
        // 1D: ceil_mode=true border scaling on [1, 2, 3, 4, 5], p=2, k=2, s=2 -> [sqrt(5), 5, sqrt(50)]
        let x1 = Tensor::from_f64(&[1.0, 2.0, 3.0, 4.0, 5.0], &[1, 1, 5], Device::Cpu)?
            .with_requires_grad(true);
        let lp1_p2 = LPPool1d::new(2.0, 2, Some(2), true)?;
        let y1 = lp1_p2.forward(&x1)?;
        assert_close(
            "lp1d ceil p=2",
            &y1.to_f64_vec()?,
            &[5.0_f64.sqrt(), 5.0, 50.0_f64.sqrt()],
            1e-12,
        );
        y1.sum_dims(&[], false)?.backward()?;
        let gx1 = x1
            .grad()
            .ok_or_else(|| FireError::BackendError("missing grad".into()))?;
        assert_close(
            "lp1d ceil p=2 grad",
            &gx1.to_f64_vec()?,
            &[
                1.0 / 5.0_f64.sqrt(),
                2.0 / 5.0_f64.sqrt(),
                0.6,
                0.8,
                2.0_f64.sqrt(),
            ],
            1e-12,
        );

        // 1D: negative inputs with odd p=1.0 and ceil_mode=true -> [-3, -1, -10], grad [1, 1, 1, 1, 2]
        let x1n = Tensor::from_f64(&[-1.0, -2.0, 3.0, -4.0, -5.0], &[1, 1, 5], Device::Cpu)?
            .with_requires_grad(true);
        let lp1_p1 = LPPool1d::new(1.0, 2, Some(2), true)?;
        let y1n = lp1_p1.forward(&x1n)?;
        assert_close(
            "lp1d neg p=1",
            &y1n.to_f64_vec()?,
            &[-3.0, -1.0, -10.0],
            1e-12,
        );
        y1n.sum_dims(&[], false)?.backward()?;
        let gx1n = x1n
            .grad()
            .ok_or_else(|| FireError::BackendError("missing grad".into()))?;
        assert_close(
            "lp1d neg p=1 grad",
            &gx1n.to_f64_vec()?,
            &[1.0, 1.0, 1.0, 1.0, 2.0],
            1e-12,
        );

        // 1D: zero-sum window with p=1.0 and p=2.0 yields exact 0.0 output and 0.0 gradient.
        let xz1 = Tensor::from_f64(&[-2.0, 2.0], &[1, 1, 2], Device::Cpu)?.with_requires_grad(true);
        let yz1 = lp_pool1d(&xz1, 1.0, 2, Some(2), false)?;
        assert_close("lp1d zero-sum p=1", &yz1.to_f64_vec()?, &[0.0], 1e-12);
        yz1.sum_dims(&[], false)?.backward()?;
        assert_close(
            "lp1d zero-sum p=1 grad",
            &xz1.grad()
                .ok_or_else(|| FireError::BackendError("missing grad".into()))?
                .to_f64_vec()?,
            &[0.0, 0.0],
            1e-12,
        );

        let xz2 =
            Tensor::from_f64(&[0.0, 0.0, 3.0], &[1, 1, 3], Device::Cpu)?.with_requires_grad(true);
        let yz2 = lp_pool1d(&xz2, 2.0, 2, Some(2), true)?;
        assert_close(
            "lp1d zero-sum p=2",
            &yz2.to_f64_vec()?,
            &[0.0, 18.0_f64.sqrt()],
            1e-12,
        );
        yz2.sum_dims(&[], false)?.backward()?;
        assert_close(
            "lp1d zero-sum p=2 grad",
            &xz2.grad()
                .ok_or_else(|| FireError::BackendError("missing grad".into()))?
                .to_f64_vec()?,
            &[0.0, 0.0, 2.0_f64.sqrt()],
            1e-12,
        );

        // 1D: odd p=3.0 preserves signed cube inside sum (positive sum [-1, 2] -> 7^(1/3),
        // negative sum [-1, -2] -> NaN) and fractional p=1.5 on negative inputs -> NaN.
        let x3p = Tensor::from_f64(&[-1.0, 2.0], &[1, 1, 2], Device::Cpu)?.with_requires_grad(true);
        let y3p = lp_pool1d(&x3p, 3.0, 2, Some(2), false)?;
        assert_close(
            "lp1d p=3 mixed",
            &y3p.to_f64_vec()?,
            &[7.0_f64.cbrt()],
            1e-12,
        );
        y3p.sum_dims(&[], false)?.backward()?;
        let g_factor = 7.0_f64.powf(-2.0 / 3.0);
        assert_close(
            "lp1d p=3 mixed grad",
            &x3p.grad()
                .ok_or_else(|| FireError::BackendError("missing grad".into()))?
                .to_f64_vec()?,
            &[g_factor, 4.0 * g_factor],
            1e-12,
        );
        let x3n = Tensor::from_f64(&[-1.0, -2.0], &[1, 1, 2], Device::Cpu)?;
        assert!(lp_pool1d(&x3n, 3.0, 2, Some(2), false)?.to_f64_vec()?[0].is_nan());
        assert!(lp_pool1d(&x3n, 1.5, 2, Some(2), false)?.to_f64_vec()?[0].is_nan());

        // 2D: ceil_mode=true on 3x3 for p=2.0 and negative inputs with p=1.0
        let x2 = Tensor::from_f64(
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
            &[1, 1, 3, 3],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        let y2 = LPPool2d::new(2.0, [2, 2], Some([2, 2]), true)?.forward(&x2)?;
        assert_close(
            "lp2d ceil p=2",
            &y2.to_f64_vec()?,
            &[46.0_f64.sqrt(), 90.0_f64.sqrt(), 226.0_f64.sqrt(), 18.0],
            1e-12,
        );
        y2.sum_dims(&[], false)?.backward()?;
        assert_close(
            "lp2d ceil p=2 grad",
            &x2.grad()
                .ok_or_else(|| FireError::BackendError("missing grad".into()))?
                .to_f64_vec()?,
            &[
                1.0 / 46.0_f64.sqrt(),
                2.0 / 46.0_f64.sqrt(),
                6.0 / 90.0_f64.sqrt(),
                4.0 / 46.0_f64.sqrt(),
                5.0 / 46.0_f64.sqrt(),
                12.0 / 90.0_f64.sqrt(),
                14.0 / 226.0_f64.sqrt(),
                16.0 / 226.0_f64.sqrt(),
                2.0,
            ],
            1e-12,
        );

        let x2n = Tensor::from_f64(
            &[-1.0, -2.0, -3.0, 4.0, -5.0, -6.0, -7.0, 8.0, -9.0],
            &[1, 1, 3, 3],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        let y2n = LPPool2d::new(1.0, [2, 2], Some([2, 2]), true)?.forward(&x2n)?;
        assert_close(
            "lp2d ceil neg p=1",
            &y2n.to_f64_vec()?,
            &[-4.0, -18.0, 2.0, -36.0],
            1e-12,
        );
        y2n.sum_dims(&[], false)?.backward()?;
        assert_close(
            "lp2d ceil neg p=1 grad",
            &x2n.grad()
                .ok_or_else(|| FireError::BackendError("missing grad".into()))?
                .to_f64_vec()?,
            &[1.0, 1.0, 2.0, 1.0, 1.0, 2.0, 2.0, 2.0, 4.0],
            1e-12,
        );

        // 3D: ceil_mode=true on 3x3x3 for p=2.0 and alternating signed inputs for p=1.0
        let x3_vals: Vec<f64> = (1..=27).map(|v| v as f64).collect();
        let x3 = Tensor::from_f64(&x3_vals, &[1, 1, 3, 3, 3], Device::Cpu)?;
        let y3 = LPPool3d::new(2.0, [2, 2, 2], Some([2, 2, 2]), true)?.forward(&x3)?;
        assert_close(
            "lp3d ceil p=2",
            &y3.to_f64_vec()?,
            &[
                25.13961017995307,
                28.77498913987632,
                36.27671429443411,
                40.24922359499622,
                59.565090447341724,
                63.7808748764079,
                72.13875518748573,
                76.36753236814714,
            ],
            1e-11,
        );

        let x3n_vals: Vec<f64> = (0..27)
            .map(|i| {
                if i % 2 == 0 {
                    (i + 1) as f64
                } else {
                    -((i + 1) as f64)
                }
            })
            .collect();
        let x3n = Tensor::from_f64(&x3n_vals, &[1, 1, 3, 3, 3], Device::Cpu)?;
        let y3n = LPPool3d::new(1.0, [2, 2, 2], Some([2, 2, 2]), true)?.forward(&x3n)?;
        assert_close(
            "lp3d ceil neg p=1",
            &y3n.to_f64_vec()?,
            &[0.0, 0.0, 0.0, -36.0, 0.0, -12.0, -4.0, 216.0],
            1e-12,
        );
        Ok(())
    }
}
