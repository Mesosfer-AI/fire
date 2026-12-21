use fire_backend::PadMode;
use fire_tensor::custom_fn::apply_custom_function;
use fire_tensor::{no_grad, Tensor};
use fire_types::{with_default_generator, DType, Device, FireError, FireResult, Generator};

use super::{f64_vec_to_tensor, scalar_like, validate_float_single};

/// Exact PyTorch SELU alpha-dropout saturation constant (`-SELU_ALPHA * SELU_SCALE`).
const ALPHA_DROPOUT_PRIME: f64 = -1.758_099_340_847_376_6;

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

pub(super) fn fractional_max_pool2d_with_gen(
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

pub(super) fn fractional_max_pool3d_with_gen(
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
