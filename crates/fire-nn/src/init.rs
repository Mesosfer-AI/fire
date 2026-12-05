//! Weight initialization routines matching `torch.nn.init`.

use fire_tensor::{no_grad, Tensor};
use fire_types::{DType, Device, FireError, FireResult, Generator};

/// Computes `(fan_in, fan_out)` for a weight tensor of rank >= 2, matching
/// `torch.nn.init._calculate_fan_in_and_fan_out`.
pub fn calculate_fan_in_and_fan_out(tensor: &Tensor) -> FireResult<(usize, usize)> {
    let dims = tensor.dims();
    if dims.len() < 2 {
        return Err(FireError::InvalidArgument(format!(
            "Fan in and fan out cannot be computed for tensor with fewer than 2 dimensions, got shape {}",
            tensor.shape()
        )));
    }
    let num_output_fmaps = dims[0];
    let num_input_fmaps = dims[1];
    let mut receptive_field_size: usize = 1;
    for &s in &dims[2..] {
        receptive_field_size = receptive_field_size.checked_mul(s).ok_or_else(|| {
            FireError::InvalidArgument(format!(
                "Receptive field size overflow for shape {}",
                tensor.shape()
            ))
        })?;
    }
    let fan_in = num_input_fmaps
        .checked_mul(receptive_field_size)
        .ok_or_else(|| {
            FireError::InvalidArgument(format!("fan_in overflow for shape {}", tensor.shape()))
        })?;
    let fan_out = num_output_fmaps
        .checked_mul(receptive_field_size)
        .ok_or_else(|| {
            FireError::InvalidArgument(format!("fan_out overflow for shape {}", tensor.shape()))
        })?;
    Ok((fan_in, fan_out))
}

/// Fills `t` with zeros in place under `no_grad`.
pub fn zeros_(t: &Tensor) -> FireResult<()> {
    no_grad(|| t.zero_())
}

/// Fills `t` with ones in place under `no_grad`.
pub fn ones_(t: &Tensor) -> FireResult<()> {
    no_grad(|| t.fill_(1.0))
}

/// Fills `t` with constant `val` in place under `no_grad`.
pub fn constant_(t: &Tensor, val: f64) -> FireResult<()> {
    no_grad(|| t.fill_(val))
}

/// Fills floating-point tensor `t` in place with `U(a, b)` samples under `no_grad`.
pub fn uniform_(t: &Tensor, a: f32, b: f32, rng: &mut Generator) -> FireResult<()> {
    if !a.is_finite() || !b.is_finite() || a > b {
        return Err(FireError::InvalidArgument(format!(
            "uniform_(): expected finite bounds with a <= b, got a={a}, b={b}"
        )));
    }
    no_grad(|| t.uniform_(a, b, rng))
}

/// Fills floating-point tensor `t` in place with `N(mean, std^2)` samples under `no_grad`.
pub fn normal_(t: &Tensor, mean: f32, std: f32, rng: &mut Generator) -> FireResult<()> {
    if !mean.is_finite() || !std.is_finite() || std < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "normal_(): expected finite mean and std >= 0, got mean={mean}, std={std}"
        )));
    }
    no_grad(|| t.normal_(mean, std, rng))
}

/// Fills `t` with Glorot/Xavier uniform values in `[-a, a]` where
/// `a = gain * sqrt(6 / (fan_in + fan_out))`.
pub fn xavier_uniform_(t: &Tensor, gain: f32, rng: &mut Generator) -> FireResult<()> {
    ensure_float_tensor("xavier_uniform_", t)?;
    if !gain.is_finite() || gain < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "xavier_uniform_(): gain must be finite and >= 0, got {gain}"
        )));
    }
    let (fan_in, fan_out) = calculate_fan_in_and_fan_out(t)?;
    if t.numel() == 0 {
        return Ok(());
    }
    let fan_sum = fan_in.checked_add(fan_out).ok_or_else(|| {
        FireError::InvalidArgument(format!(
            "xavier_uniform_(): fan_in + fan_out overflow for shape {}",
            t.shape()
        ))
    })?;
    let std = f64::from(gain) * (2.0 / fan_sum as f64).sqrt();
    let bound = (3.0_f64.sqrt() * std) as f32;
    uniform_(t, -bound, bound, rng)
}

/// Fills `t` with Glorot/Xavier normal values `N(0, std^2)` where
/// `std = gain * sqrt(2 / (fan_in + fan_out))`.
pub fn xavier_normal_(t: &Tensor, gain: f32, rng: &mut Generator) -> FireResult<()> {
    ensure_float_tensor("xavier_normal_", t)?;
    if !gain.is_finite() || gain < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "xavier_normal_(): gain must be finite and >= 0, got {gain}"
        )));
    }
    let (fan_in, fan_out) = calculate_fan_in_and_fan_out(t)?;
    if t.numel() == 0 {
        return Ok(());
    }
    let fan_sum = fan_in.checked_add(fan_out).ok_or_else(|| {
        FireError::InvalidArgument(format!(
            "xavier_normal_(): fan_in + fan_out overflow for shape {}",
            t.shape()
        ))
    })?;
    let std = (f64::from(gain) * (2.0 / fan_sum as f64).sqrt()) as f32;
    normal_(t, 0.0, std, rng)
}

/// Fills `t` with He/Kaiming uniform values in `[-bound, bound]` where
/// `gain = sqrt(2 / (1 + a^2))` and `bound = sqrt(3) * gain / sqrt(fan)`.
pub fn kaiming_uniform_(
    t: &Tensor,
    a: f32,
    fan_out_mode: bool,
    rng: &mut Generator,
) -> FireResult<()> {
    ensure_float_tensor("kaiming_uniform_", t)?;
    if !a.is_finite() {
        return Err(FireError::InvalidArgument(format!(
            "kaiming_uniform_(): negative slope a must be finite, got {a}"
        )));
    }
    let (fan_in, fan_out) = calculate_fan_in_and_fan_out(t)?;
    if t.numel() == 0 {
        return Ok(());
    }
    let fan = if fan_out_mode { fan_out } else { fan_in };
    let gain = (2.0 / (1.0 + f64::from(a) * f64::from(a))).sqrt();
    let std = gain / (fan as f64).sqrt();
    let bound = (3.0_f64.sqrt() * std) as f32;
    uniform_(t, -bound, bound, rng)
}

/// Fills `t` with He/Kaiming normal values `N(0, std^2)` where
/// `gain = sqrt(2 / (1 + a^2))` and `std = gain / sqrt(fan)`.
pub fn kaiming_normal_(
    t: &Tensor,
    a: f32,
    fan_out_mode: bool,
    rng: &mut Generator,
) -> FireResult<()> {
    ensure_float_tensor("kaiming_normal_", t)?;
    if !a.is_finite() {
        return Err(FireError::InvalidArgument(format!(
            "kaiming_normal_(): negative slope a must be finite, got {a}"
        )));
    }
    let (fan_in, fan_out) = calculate_fan_in_and_fan_out(t)?;
    if t.numel() == 0 {
        return Ok(());
    }
    let fan = if fan_out_mode { fan_out } else { fan_in };
    let gain = (2.0 / (1.0 + f64::from(a) * f64::from(a))).sqrt();
    let std = (gain / (fan as f64).sqrt()) as f32;
    normal_(t, 0.0, std, rng)
}

/// Fills `t` with samples from a truncated normal `N(mean, std^2)` restricted to `[a, b]`.
///
/// Uses direct normal rejection sampling when the interval carries >30% probability mass and
/// uniform-envelope rejection sampling in the tail, matching `torch.nn.init.trunc_normal_`.
pub fn trunc_normal_(
    t: &Tensor,
    mean: f32,
    std: f32,
    a: f32,
    b: f32,
    rng: &mut Generator,
) -> FireResult<()> {
    ensure_float_tensor("trunc_normal_", t)?;
    if !mean.is_finite() || !std.is_finite() || !a.is_finite() || !b.is_finite() {
        return Err(FireError::InvalidArgument(format!(
            "trunc_normal_(): mean={mean}, std={std}, a={a}, b={b} must all be finite"
        )));
    }
    if std < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "trunc_normal_(): std must be >= 0, got {std}"
        )));
    }
    if a > b {
        return Err(FireError::InvalidArgument(format!(
            "trunc_normal_(): expected a <= b, got a={a}, b={b}"
        )));
    }
    if std == 0.0 {
        if !(a..=b).contains(&mean) {
            return Err(FireError::InvalidArgument(format!(
                "trunc_normal_(): std == 0 requires mean ({mean}) inside [{a}, {b}]"
            )));
        }
        return constant_(t, f64::from(mean));
    }
    if a == b {
        return constant_(t, f64::from(a));
    }
    if t.device() == Device::Meta || t.numel() == 0 {
        return no_grad(|| t.zero_());
    }

    let dtype = t.dtype();
    let quantize = |v: f32| -> f32 {
        match dtype {
            DType::F16 => DType::f16_bits_to_f32(DType::f32_to_f16_bits(v)),
            DType::BF16 => DType::bf16_bits_to_f32(DType::f32_to_bf16_bits(v)),
            _ => v,
        }
    };
    let lo = quantize(a);
    let hi = quantize(b);
    let mean64 = f64::from(mean);
    let std64 = f64::from(std);
    let mass =
        norm_cdf((f64::from(b) - mean64) / std64) - norm_cdf((f64::from(a) - mean64) / std64);

    let mut vals = Vec::with_capacity(t.numel());
    if mass > 0.3 {
        for _ in 0..t.numel() {
            let mut chosen = mean.clamp(lo, hi);
            for _ in 0..100_000 {
                let cand = rng.next_normal_scaled_f32(mean, std);
                let q = quantize(cand);
                if (lo..=hi).contains(&q) && (a..=b).contains(&cand) {
                    chosen = cand;
                    break;
                }
            }
            vals.push(chosen);
        }
    } else {
        let mode = mean64.clamp(f64::from(a), f64::from(b));
        let log_peak = -0.5 * ((mode - mean64) / std64).powi(2);
        for _ in 0..t.numel() {
            let mut chosen = (mode as f32).clamp(lo, hi);
            for _ in 0..100_000 {
                let cand = rng.next_uniform_f32(a, b);
                let q = quantize(cand);
                if !(lo..=hi).contains(&q) {
                    continue;
                }
                let log_ratio = -0.5 * ((f64::from(cand) - mean64) / std64).powi(2) - log_peak;
                let u = f64::from(rng.next_f32());
                if u.ln() <= log_ratio {
                    chosen = cand;
                    break;
                }
            }
            vals.push(chosen);
        }
    }

    no_grad(|| t.copy_from_f32_(&vals))
}

fn ensure_float_tensor(op: &str, t: &Tensor) -> FireResult<()> {
    if !t.dtype().is_floating_point() {
        return Err(FireError::DTypeMismatch(format!(
            "{op}(): requires floating-point dtype, got {}",
            t.dtype()
        )));
    }
    Ok(())
}

/// Standard normal CDF `Phi(z)` via Abramowitz & Stegun 7.1.26 (`erf` max error < 1.5e-7).
fn norm_cdf(z: f64) -> f64 {
    let scaled = z * std::f64::consts::FRAC_1_SQRT_2;
    let sign = if scaled < 0.0 { -1.0 } else { 1.0 };
    let x = scaled.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let poly = ((((1.061_405_429 * t - 1.453_152_027) * t + 1.421_413_741) * t - 0.284_496_736)
        * t
        + 0.254_829_592)
        * t;
    let erf = sign * (1.0 - poly * (-x * x).exp());
    0.5 * (1.0 + erf)
}
