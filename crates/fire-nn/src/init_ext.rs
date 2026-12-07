//! Complete `torch.nn.init` parity initializers for `fire-nn`.
//!
//! Every in-place `*_` initializer validates its arguments, mutates the target tensor inside
//! [`fire_tensor::no_grad`] (safe on `requires_grad = true` leaf parameters and bumping storage
//! versions), and returns a handle to the mutated tensor matching `torch.nn.init.*_`.

use std::f64::consts::{FRAC_1_SQRT_2, PI, SQRT_2};

use fire_backend::cpu::elementwise::{erf_f64, erfc_f64};
use fire_tensor::ops::linalg_full::QrMode;
use fire_tensor::{no_grad, Tensor};
use fire_types::{with_default_generator, Device, FireError, FireResult, Generator};

/// $\sqrt{\pi}$.
const SQRT_PI: f64 = 1.772_453_850_905_516;

// ============================================================================
// Internal Shared Validation, RNG, and Special-Math Helpers
// ============================================================================

fn ensure_float_tensor(op: &str, t: &Tensor) -> FireResult<()> {
    if !t.dtype().is_floating_point() {
        return Err(FireError::DTypeMismatch(format!(
            "{op}(): requires floating-point dtype, got {}",
            t.dtype()
        )));
    }
    Ok(())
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
fn next_uniform_01_f64(rng: &mut Generator) -> f64 {
    ((rng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

#[inline]
fn next_uniform_f64(rng: &mut Generator, low: f64, high: f64) -> f64 {
    if low >= high {
        return low;
    }
    let u = next_uniform_01_f64(rng);
    let span = high - low;
    if span.is_finite() {
        (low + u * span).clamp(low, high)
    } else {
        (low * (1.0 - u) + high * u).clamp(low, high)
    }
}

#[inline]
fn next_normal_f64(rng: &mut Generator) -> f64 {
    // Box-Muller in f64 with u1 strictly in (0, 1] so ln(u1) is always finite.
    let u1 = (((rng.next_u64() >> 11) + 1) as f64) * (1.0 / ((1u64 << 53) as f64));
    let u2 = next_uniform_01_f64(rng);
    (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
}

#[inline]
fn next_usize_below(rng: &mut Generator, upper: usize) -> usize {
    debug_assert!(upper > 0);
    let bound = upper as u64;
    let threshold = u64::MAX - (u64::MAX % bound);
    loop {
        let r = rng.next_u64();
        if r < threshold {
            return (r % bound) as usize;
        }
    }
}

#[inline]
fn norm_cdf(z: f64) -> f64 {
    if z < 0.0 {
        0.5 * erfc_f64(-z * FRAC_1_SQRT_2)
    } else {
        0.5 * (1.0 + erf_f64(z * FRAC_1_SQRT_2))
    }
}

/// Acklam rational initial approximation to $\Phi^{-1}(p)$ for $p \in (0, 1)$.
#[inline]
fn ndtri_acklam(p: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969_683_028_665_376e+01,
        2.209_460_984_245_205e+02,
        -2.759_285_104_469_687e+02,
        1.383_577_518_672_69e+02,
        -3.066_479_806_614_716e+01,
        2.506_628_277_459_239e+00,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e+01,
        1.615_858_368_580_409e+02,
        -1.556_989_798_598_866e+02,
        6.680_131_188_771_972e+01,
        -1.328_068_155_288_572e+01,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-03,
        -3.223_964_580_411_365e-01,
        -2.400_758_277_161_838e+00,
        -2.549_732_539_343_734e+00,
        4.374_664_141_464_968e+00,
        2.938_163_982_698_783e+00,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-03,
        3.224_671_290_700_398e-01,
        2.445_134_137_142_996e+00,
        3.754_408_661_907_416e+00,
    ];
    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

/// High-precision inverse error function $\operatorname{erfinv}(x)$ ($< 10^{-14}$ error on $(-1, 1)$).
fn erfinv_f64(x: f64) -> f64 {
    if x.is_nan() || !(-1.0..=1.0).contains(&x) {
        return f64::NAN;
    }
    if x == -1.0 {
        return f64::NEG_INFINITY;
    }
    if x == 1.0 {
        return f64::INFINITY;
    }
    if x == 0.0 {
        return 0.0;
    }

    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();

    let mut y = if ax <= 0.5 {
        ndtri_acklam(0.5 + 0.5 * ax) * FRAC_1_SQRT_2
    } else {
        -ndtri_acklam(0.5 * (1.0 - ax)) * FRAC_1_SQRT_2
    };

    // Two Halley refinement steps on erf(y) - ax = 0 (or (1 - ax) - erfc(y) = 0 in the tail).
    let c = 1.0 - ax;
    for _ in 0..2 {
        let err = if ax <= 0.5 {
            erf_f64(y) - ax
        } else {
            c - erfc_f64(y)
        };
        let y2 = y * y;
        let u = if y2 <= 700.0 {
            err * (0.5 * SQRT_PI) * y2.exp()
        } else {
            let s = (0.5 * y2).exp();
            ((err * (0.5 * SQRT_PI)) * s) * s
        };
        if !u.is_finite() {
            break;
        }
        let denom = 1.0 + y * u;
        if denom == 0.0 || !denom.is_finite() {
            break;
        }
        y -= u / denom;
    }

    sign * y
}

fn write_f64_values_in_place(tensor: &Tensor, vals: &[f64]) -> FireResult<()> {
    no_grad(|| {
        let src = Tensor::from_f64(vals, tensor.dims(), Device::Cpu)?;
        tensor.copy_(&src)
    })
}

fn parse_kaiming_mode(op: &str, mode: &str) -> FireResult<bool> {
    match mode.to_ascii_lowercase().as_str() {
        "fan_in" => Ok(false),
        "fan_out" => Ok(true),
        _ => Err(FireError::InvalidArgument(format!(
            "{op}(): mode '{mode}' not supported, please use one of ['fan_in', 'fan_out']"
        ))),
    }
}

// ============================================================================
// Public `torch.nn.init` Parity API
// ============================================================================

/// Computes `(fan_in, fan_out)` for a weight shape of rank >= 2, matching
/// `torch.nn.init._calculate_fan_in_and_fan_out`.
pub fn calculate_fan_in_and_fan_out(shape: &[usize]) -> FireResult<(usize, usize)> {
    if shape.len() < 2 {
        return Err(FireError::InvalidArgument(format!(
            "Fan in and fan out cannot be computed for tensor with fewer than 2 dimensions, got shape {shape:?}"
        )));
    }
    let num_output_fmaps = shape[0];
    let num_input_fmaps = shape[1];
    let mut receptive_field_size: usize = 1;
    for &s in &shape[2..] {
        receptive_field_size = receptive_field_size.checked_mul(s).ok_or_else(|| {
            FireError::InvalidArgument(format!("Receptive field size overflow for shape {shape:?}"))
        })?;
    }
    let fan_in = num_input_fmaps
        .checked_mul(receptive_field_size)
        .ok_or_else(|| {
            FireError::InvalidArgument(format!("fan_in overflow for shape {shape:?}"))
        })?;
    let fan_out = num_output_fmaps
        .checked_mul(receptive_field_size)
        .ok_or_else(|| {
            FireError::InvalidArgument(format!("fan_out overflow for shape {shape:?}"))
        })?;
    Ok((fan_in, fan_out))
}

/// Returns the recommended gain value for the given `nonlinearity`, matching
/// `torch.nn.init.calculate_gain`.
pub fn calculate_gain(nonlinearity: &str, param: Option<f64>) -> FireResult<f64> {
    match nonlinearity {
        "linear" | "conv1d" | "conv2d" | "conv3d" | "conv_transpose1d" | "conv_transpose2d"
        | "conv_transpose3d" | "sigmoid" => Ok(1.0),
        "tanh" => Ok(5.0 / 3.0),
        "relu" => Ok(SQRT_2),
        "leaky_relu" => {
            let negative_slope = match param {
                None => 0.01,
                Some(a) => {
                    if !a.is_finite() {
                        return Err(FireError::InvalidArgument(format!(
                            "calculate_gain('leaky_relu'): negative_slope must be finite, got {a}"
                        )));
                    }
                    a
                }
            };
            Ok(SQRT_2 / negative_slope.hypot(1.0))
        }
        "selu" => Ok(0.75),
        other => Err(FireError::InvalidArgument(format!(
            "calculate_gain(): unsupported nonlinearity '{other}'"
        ))),
    }
}

/// Fills `tensor` with zeros in place under `no_grad`, matching `torch.nn.init.zeros_`.
pub fn zeros_(tensor: &Tensor) -> FireResult<Tensor> {
    crate::init::zeros_(tensor)?;
    Ok(tensor.clone())
}

/// Fills `tensor` with ones in place under `no_grad`, matching `torch.nn.init.ones_`.
pub fn ones_(tensor: &Tensor) -> FireResult<Tensor> {
    crate::init::ones_(tensor)?;
    Ok(tensor.clone())
}

/// Fills `tensor` with constant `val` in place under `no_grad`, matching `torch.nn.init.constant_`.
pub fn constant_(tensor: &Tensor, val: f64) -> FireResult<Tensor> {
    crate::init::constant_(tensor, val)?;
    Ok(tensor.clone())
}

/// Fills floating-point `tensor` in place with `U(a, b)` samples under `no_grad`,
/// matching `torch.nn.init.uniform_`.
pub fn uniform_(
    tensor: &Tensor,
    a: f64,
    b: f64,
    gen: Option<&mut Generator>,
) -> FireResult<Tensor> {
    ensure_float_tensor("uniform_", tensor)?;
    if !a.is_finite() || !b.is_finite() || a > b {
        return Err(FireError::InvalidArgument(format!(
            "uniform_(): expected finite bounds with a <= b, got a={a}, b={b}"
        )));
    }
    if tensor.device() == Device::Meta || tensor.numel() == 0 {
        crate::init::zeros_(tensor)?;
        return Ok(tensor.clone());
    }
    if a == b {
        return constant_(tensor, a);
    }

    let numel = tensor.numel();
    let vals = with_rng(gen, |rng| {
        let mut v = Vec::with_capacity(numel);
        for _ in 0..numel {
            v.push(next_uniform_f64(rng, a, b));
        }
        Ok(v)
    })?;
    write_f64_values_in_place(tensor, &vals)?;
    Ok(tensor.clone())
}

/// Fills floating-point `tensor` in place with `N(mean, std^2)` samples under `no_grad`,
/// matching `torch.nn.init.normal_`.
pub fn normal_(
    tensor: &Tensor,
    mean: f64,
    std: f64,
    gen: Option<&mut Generator>,
) -> FireResult<Tensor> {
    ensure_float_tensor("normal_", tensor)?;
    if !mean.is_finite() || !std.is_finite() || std < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "normal_(): expected finite mean and std >= 0, got mean={mean}, std={std}"
        )));
    }
    if tensor.device() == Device::Meta || tensor.numel() == 0 {
        crate::init::zeros_(tensor)?;
        return Ok(tensor.clone());
    }
    if std == 0.0 {
        return constant_(tensor, mean);
    }

    let numel = tensor.numel();
    let vals = with_rng(gen, |rng| {
        let mut v = Vec::with_capacity(numel);
        for _ in 0..numel {
            v.push(mean + std * next_normal_f64(rng));
        }
        Ok(v)
    })?;
    write_f64_values_in_place(tensor, &vals)?;
    Ok(tensor.clone())
}

/// Fills `tensor` in place with Glorot/Xavier uniform values in `[-bound, bound]` where
/// `bound = gain * sqrt(6 / (fan_in + fan_out))`, matching `torch.nn.init.xavier_uniform_`.
pub fn xavier_uniform_(
    tensor: &Tensor,
    gain: f64,
    gen: Option<&mut Generator>,
) -> FireResult<Tensor> {
    ensure_float_tensor("xavier_uniform_", tensor)?;
    if !gain.is_finite() || gain < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "xavier_uniform_(): gain must be finite and >= 0, got {gain}"
        )));
    }
    let (fan_in, fan_out) = calculate_fan_in_and_fan_out(tensor.dims())?;
    if tensor.numel() == 0 {
        crate::init::zeros_(tensor)?;
        return Ok(tensor.clone());
    }
    let fan_sum = fan_in.checked_add(fan_out).ok_or_else(|| {
        FireError::InvalidArgument(format!(
            "xavier_uniform_(): fan_in + fan_out overflow for shape {}",
            tensor.shape()
        ))
    })?;
    if fan_sum == 0 {
        return Err(FireError::InvalidArgument(format!(
            "xavier_uniform_(): fan_in + fan_out must be > 0 for shape {}",
            tensor.shape()
        )));
    }
    let bound = gain * (6.0 / fan_sum as f64).sqrt();
    uniform_(tensor, -bound, bound, gen)
}

/// Fills `tensor` in place with Glorot/Xavier normal values `N(0, std^2)` where
/// `std = gain * sqrt(2 / (fan_in + fan_out))`, matching `torch.nn.init.xavier_normal_`.
pub fn xavier_normal_(
    tensor: &Tensor,
    gain: f64,
    gen: Option<&mut Generator>,
) -> FireResult<Tensor> {
    ensure_float_tensor("xavier_normal_", tensor)?;
    if !gain.is_finite() || gain < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "xavier_normal_(): gain must be finite and >= 0, got {gain}"
        )));
    }
    let (fan_in, fan_out) = calculate_fan_in_and_fan_out(tensor.dims())?;
    if tensor.numel() == 0 {
        crate::init::zeros_(tensor)?;
        return Ok(tensor.clone());
    }
    let fan_sum = fan_in.checked_add(fan_out).ok_or_else(|| {
        FireError::InvalidArgument(format!(
            "xavier_normal_(): fan_in + fan_out overflow for shape {}",
            tensor.shape()
        ))
    })?;
    if fan_sum == 0 {
        return Err(FireError::InvalidArgument(format!(
            "xavier_normal_(): fan_in + fan_out must be > 0 for shape {}",
            tensor.shape()
        )));
    }
    let std = gain * (2.0 / fan_sum as f64).sqrt();
    normal_(tensor, 0.0, std, gen)
}

/// Fills `tensor` in place with He/Kaiming uniform values in `[-bound, bound]` where
/// `bound = sqrt(3) * gain / sqrt(fan)`, matching `torch.nn.init.kaiming_uniform_`.
pub fn kaiming_uniform_(
    tensor: &Tensor,
    a: f64,
    mode: &str,
    nonlinearity: &str,
    gen: Option<&mut Generator>,
) -> FireResult<Tensor> {
    ensure_float_tensor("kaiming_uniform_", tensor)?;
    if !a.is_finite() {
        return Err(FireError::InvalidArgument(format!(
            "kaiming_uniform_(): negative slope a must be finite, got {a}"
        )));
    }
    let fan_out_mode = parse_kaiming_mode("kaiming_uniform_", mode)?;
    let (fan_in, fan_out) = calculate_fan_in_and_fan_out(tensor.dims())?;
    let gain = calculate_gain(nonlinearity, Some(a))?;
    if tensor.numel() == 0 {
        crate::init::zeros_(tensor)?;
        return Ok(tensor.clone());
    }
    let fan = if fan_out_mode { fan_out } else { fan_in };
    if fan == 0 {
        return Err(FireError::InvalidArgument(format!(
            "kaiming_uniform_(): selected fan must be > 0 for shape {}",
            tensor.shape()
        )));
    }
    let bound = 3.0_f64.sqrt() * gain / (fan as f64).sqrt();
    uniform_(tensor, -bound, bound, gen)
}

/// Fills `tensor` in place with He/Kaiming normal values `N(0, std^2)` where
/// `std = gain / sqrt(fan)`, matching `torch.nn.init.kaiming_normal_`.
pub fn kaiming_normal_(
    tensor: &Tensor,
    a: f64,
    mode: &str,
    nonlinearity: &str,
    gen: Option<&mut Generator>,
) -> FireResult<Tensor> {
    ensure_float_tensor("kaiming_normal_", tensor)?;
    if !a.is_finite() {
        return Err(FireError::InvalidArgument(format!(
            "kaiming_normal_(): negative slope a must be finite, got {a}"
        )));
    }
    let fan_out_mode = parse_kaiming_mode("kaiming_normal_", mode)?;
    let (fan_in, fan_out) = calculate_fan_in_and_fan_out(tensor.dims())?;
    let gain = calculate_gain(nonlinearity, Some(a))?;
    if tensor.numel() == 0 {
        crate::init::zeros_(tensor)?;
        return Ok(tensor.clone());
    }
    let fan = if fan_out_mode { fan_out } else { fan_in };
    if fan == 0 {
        return Err(FireError::InvalidArgument(format!(
            "kaiming_normal_(): selected fan must be > 0 for shape {}",
            tensor.shape()
        )));
    }
    let std = gain / (fan as f64).sqrt();
    normal_(tensor, 0.0, std, gen)
}

/// Fills `tensor` in place with inverse-CDF truncated normal samples in `[a, b]`, matching
/// `torch.nn.init.trunc_normal_`:
///
/// 1. `l = norm_cdf((a - mean) / std)`, `u = norm_cdf((b - mean) / std)`
/// 2. Sample `z ~ U(2l - 1, 2u - 1)`
/// 3. Transform `clamp(erfinv(z) * std * sqrt(2) + mean, a, b)`.
pub fn trunc_normal_(
    tensor: &Tensor,
    mean: f64,
    std: f64,
    a: f64,
    b: f64,
    gen: Option<&mut Generator>,
) -> FireResult<Tensor> {
    ensure_float_tensor("trunc_normal_", tensor)?;
    if !mean.is_finite() || !std.is_finite() || !a.is_finite() || !b.is_finite() {
        return Err(FireError::InvalidArgument(format!(
            "trunc_normal_(): mean={mean}, std={std}, a={a}, b={b} must all be finite"
        )));
    }
    if std <= 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "trunc_normal_(): std must be > 0, got {std}"
        )));
    }
    if a > b {
        return Err(FireError::InvalidArgument(format!(
            "trunc_normal_(): expected a <= b, got a={a}, b={b}"
        )));
    }
    if tensor.device() == Device::Meta || tensor.numel() == 0 {
        crate::init::zeros_(tensor)?;
        return Ok(tensor.clone());
    }
    if a == b {
        return constant_(tensor, a);
    }

    let l = norm_cdf((a - mean) / std);
    let u = norm_cdf((b - mean) / std);
    let low = (2.0 * l - 1.0).clamp(-1.0, 1.0);
    let high = (2.0 * u - 1.0).clamp(low, 1.0);

    let numel = tensor.numel();
    let vals = with_rng(gen, |rng| {
        let mut v = Vec::with_capacity(numel);
        for _ in 0..numel {
            let sample = next_uniform_f64(rng, low, high);
            let drawn = ((erfinv_f64(sample) * SQRT_2) * std + mean).clamp(a, b);
            v.push(drawn);
        }
        Ok(v)
    })?;
    write_f64_values_in_place(tensor, &vals)?;
    Ok(tensor.clone())
}

/// Fills `tensor` (rank >= 2) in place with a (semi-)orthogonal matrix scaled by `gain` via QR
/// decomposition with Mezzadri diagonal sign correction, matching `torch.nn.init.orthogonal_`.
pub fn orthogonal_(tensor: &Tensor, gain: f64, gen: Option<&mut Generator>) -> FireResult<Tensor> {
    ensure_float_tensor("orthogonal_", tensor)?;
    if tensor.rank() < 2 {
        return Err(FireError::InvalidArgument(format!(
            "orthogonal_(): only tensors with 2 or more dimensions are supported, got shape {}",
            tensor.shape()
        )));
    }
    if !gain.is_finite() {
        return Err(FireError::InvalidArgument(format!(
            "orthogonal_(): gain must be finite, got {gain}"
        )));
    }
    if tensor.device() == Device::Meta || tensor.numel() == 0 {
        crate::init::zeros_(tensor)?;
        return Ok(tensor.clone());
    }

    let rows = tensor.dims()[0];
    let cols = tensor.numel() / rows;
    let numel = tensor.numel();
    let vals = with_rng(gen, |rng| {
        let mut v = Vec::with_capacity(numel);
        for _ in 0..numel {
            v.push(next_normal_f64(rng));
        }
        Ok(v)
    })?;

    no_grad(|| -> FireResult<()> {
        let mut flattened = Tensor::from_f64(&vals, &[rows, cols], Device::Cpu)?;
        if rows < cols {
            flattened = flattened.t()?.contiguous()?;
        }
        let (q, r) = flattened.qr(QrMode::Reduced)?;
        let d = r.diag(0)?;
        let neg_one = Tensor::full_with_dtype(&[1], -1.0, d.dtype(), d.device())?;
        let pos_one = Tensor::full_with_dtype(&[1], 1.0, d.dtype(), d.device())?;
        let ph = Tensor::where_cond(&d.lt_scalar(0.0)?, &neg_one, &pos_one)?;
        let mut q = q.mul(&ph.unsqueeze(0)?)?;
        if rows < cols {
            q = q.t()?.contiguous()?;
        }
        if gain != 1.0 {
            let g = Tensor::full_with_dtype(&[1], gain, q.dtype(), q.device())?;
            q = q.mul(&g)?;
        }
        let reshaped = q.reshape(tensor.dims())?;
        tensor.copy_(&reshaped)
    })?;

    Ok(tensor.clone())
}

/// Fills 2D `tensor` in place with the identity matrix (`1` on main diagonal, `0` elsewhere)
/// under `no_grad`, matching `torch.nn.init.eye_`.
pub fn eye_(tensor: &Tensor) -> FireResult<Tensor> {
    if tensor.rank() != 2 {
        return Err(FireError::InvalidArgument(format!(
            "eye_(): only tensors with 2 dimensions are supported, got shape {}",
            tensor.shape()
        )));
    }
    let rows = tensor.dims()[0];
    let cols = tensor.dims()[1];
    no_grad(|| -> FireResult<()> {
        tensor.zero_()?;
        if rows > 0 && cols > 0 && tensor.device() != Device::Meta {
            tensor.diagonal(0, 0, 1)?.fill_(1.0)?;
        }
        Ok(())
    })?;
    Ok(tensor.clone())
}

/// Fills a 3D, 4D, or 5D convolution weight tensor in place with the Dirac delta function
/// (preserving inputs across `groups` channels), matching `torch.nn.init.dirac_`.
pub fn dirac_(tensor: &Tensor, groups: usize) -> FireResult<Tensor> {
    let rank = tensor.rank();
    if !(3..=5).contains(&rank) {
        return Err(FireError::InvalidArgument(format!(
            "dirac_(): only tensors with 3, 4, or 5 dimensions are supported, got shape {}",
            tensor.shape()
        )));
    }
    if groups == 0 {
        return Err(FireError::InvalidArgument(
            "dirac_(): groups must be >= 1, got 0".into(),
        ));
    }
    let dims = tensor.dims();
    if !dims[0].is_multiple_of(groups) {
        return Err(FireError::InvalidArgument(format!(
            "dirac_(): dim 0 ({}) must be divisible by groups ({groups})",
            dims[0]
        )));
    }
    if tensor.device() == Device::Meta || tensor.numel() == 0 {
        crate::init::zeros_(tensor)?;
        return Ok(tensor.clone());
    }

    let out_per_group = dims[0] / groups;
    let in_channels = dims[1];

    no_grad(|| -> FireResult<()> {
        tensor.zero_()?;
        if out_per_group == 0 || in_channels == 0 {
            return Ok(());
        }
        let mut center = tensor.select(2, (dims[2] / 2) as isize)?;
        for &spatial_len in &dims[3..] {
            center = center.select(2, (spatial_len / 2) as isize)?;
        }
        for g in 0..groups {
            let grp = center.narrow(0, g * out_per_group, out_per_group)?;
            grp.diagonal(0, 0, 1)?.fill_(1.0)?;
        }
        Ok(())
    })?;

    Ok(tensor.clone())
}

/// Fills 2D `tensor` in place with `N(0, std^2)` entries and zeros `ceil(sparsity * rows)`
/// random rows per column under `no_grad`, matching `torch.nn.init.sparse_`.
pub fn sparse_(
    tensor: &Tensor,
    sparsity: f64,
    std: f64,
    gen: Option<&mut Generator>,
) -> FireResult<Tensor> {
    ensure_float_tensor("sparse_", tensor)?;
    if tensor.rank() != 2 {
        return Err(FireError::InvalidArgument(format!(
            "sparse_(): only tensors with 2 dimensions are supported, got shape {}",
            tensor.shape()
        )));
    }
    if !sparsity.is_finite() || !(0.0..=1.0).contains(&sparsity) {
        return Err(FireError::InvalidArgument(format!(
            "sparse_(): sparsity must be finite and in [0.0, 1.0], got {sparsity}"
        )));
    }
    if !std.is_finite() || std < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "sparse_(): std must be finite and >= 0, got {std}"
        )));
    }
    if tensor.device() == Device::Meta || tensor.numel() == 0 {
        crate::init::zeros_(tensor)?;
        return Ok(tensor.clone());
    }

    let rows = tensor.dims()[0];
    let cols = tensor.dims()[1];
    let num_zeros = ((sparsity * rows as f64).ceil() as usize).min(rows);
    let numel = tensor.numel();

    let vals = with_rng(gen, |rng| {
        let mut v = Vec::with_capacity(numel);
        if std == 0.0 {
            v.resize(numel, 0.0);
        } else {
            for _ in 0..numel {
                v.push(std * next_normal_f64(rng));
            }
        }
        if num_zeros > 0 {
            let mut row_indices: Vec<usize> = (0..rows).collect();
            for col in 0..cols {
                for i in 0..num_zeros {
                    let j = i + next_usize_below(rng, rows - i);
                    row_indices.swap(i, j);
                    v[row_indices[i] * cols + col] = 0.0;
                }
            }
        }
        Ok(v)
    })?;

    write_f64_values_in_place(tensor, &vals)?;
    Ok(tensor.clone())
}

// ============================================================================
// Non-Underscore Convenience Aliases (`torch.nn.init` Compatibility)
// ============================================================================

/// Non-underscore alias for [`zeros_`].
pub fn zeros(tensor: &Tensor) -> FireResult<Tensor> {
    zeros_(tensor)
}

/// Non-underscore alias for [`ones_`].
pub fn ones(tensor: &Tensor) -> FireResult<Tensor> {
    ones_(tensor)
}

/// Non-underscore alias for [`constant_`].
pub fn constant(tensor: &Tensor, val: f64) -> FireResult<Tensor> {
    constant_(tensor, val)
}

/// Non-underscore alias for [`uniform_`].
pub fn uniform(tensor: &Tensor, a: f64, b: f64, gen: Option<&mut Generator>) -> FireResult<Tensor> {
    uniform_(tensor, a, b, gen)
}

/// Non-underscore alias for [`normal_`].
pub fn normal(
    tensor: &Tensor,
    mean: f64,
    std: f64,
    gen: Option<&mut Generator>,
) -> FireResult<Tensor> {
    normal_(tensor, mean, std, gen)
}

/// Non-underscore alias for [`xavier_uniform_`].
pub fn xavier_uniform(
    tensor: &Tensor,
    gain: f64,
    gen: Option<&mut Generator>,
) -> FireResult<Tensor> {
    xavier_uniform_(tensor, gain, gen)
}

/// Non-underscore alias for [`xavier_normal_`].
pub fn xavier_normal(
    tensor: &Tensor,
    gain: f64,
    gen: Option<&mut Generator>,
) -> FireResult<Tensor> {
    xavier_normal_(tensor, gain, gen)
}

/// Non-underscore alias for [`kaiming_uniform_`].
pub fn kaiming_uniform(
    tensor: &Tensor,
    a: f64,
    mode: &str,
    nonlinearity: &str,
    gen: Option<&mut Generator>,
) -> FireResult<Tensor> {
    kaiming_uniform_(tensor, a, mode, nonlinearity, gen)
}

/// Non-underscore alias for [`kaiming_normal_`].
pub fn kaiming_normal(
    tensor: &Tensor,
    a: f64,
    mode: &str,
    nonlinearity: &str,
    gen: Option<&mut Generator>,
) -> FireResult<Tensor> {
    kaiming_normal_(tensor, a, mode, nonlinearity, gen)
}

/// Non-underscore alias for [`trunc_normal_`].
pub fn trunc_normal(
    tensor: &Tensor,
    mean: f64,
    std: f64,
    a: f64,
    b: f64,
    gen: Option<&mut Generator>,
) -> FireResult<Tensor> {
    trunc_normal_(tensor, mean, std, a, b, gen)
}

/// Non-underscore alias for [`orthogonal_`].
pub fn orthogonal(tensor: &Tensor, gain: f64, gen: Option<&mut Generator>) -> FireResult<Tensor> {
    orthogonal_(tensor, gain, gen)
}

/// Non-underscore alias for [`eye_`].
pub fn eye(tensor: &Tensor) -> FireResult<Tensor> {
    eye_(tensor)
}

/// Non-underscore alias for [`dirac_`].
pub fn dirac(tensor: &Tensor, groups: usize) -> FireResult<Tensor> {
    dirac_(tensor, groups)
}

/// Non-underscore alias for [`sparse_`].
pub fn sparse(
    tensor: &Tensor,
    sparsity: f64,
    std: f64,
    gen: Option<&mut Generator>,
) -> FireResult<Tensor> {
    sparse_(tensor, sparsity, std, gen)
}

#[cfg(test)]
mod tests {
    use std::f64::consts::SQRT_2;

    use fire_tensor::Tensor;
    use fire_types::{DType, Device, FireError, FireResult, Generator};

    use super::*;

    #[test]
    fn fan_and_gain_match_pytorch() -> FireResult<()> {
        assert_eq!(calculate_fan_in_and_fan_out(&[16, 8])?, (8, 16));
        assert_eq!(calculate_fan_in_and_fan_out(&[16, 8, 3, 5])?, (120, 240));
        assert!(matches!(
            calculate_fan_in_and_fan_out(&[8]),
            Err(FireError::InvalidArgument(_))
        ));

        assert!((calculate_gain("linear", None)? - 1.0).abs() < 1e-12);
        assert!((calculate_gain("conv2d", None)? - 1.0).abs() < 1e-12);
        assert!((calculate_gain("conv_transpose3d", None)? - 1.0).abs() < 1e-12);
        assert!((calculate_gain("sigmoid", None)? - 1.0).abs() < 1e-12);
        assert!((calculate_gain("tanh", None)? - (5.0 / 3.0)).abs() < 1e-12);
        assert!((calculate_gain("relu", None)? - SQRT_2).abs() < 1e-12);
        assert!(
            (calculate_gain("leaky_relu", None)? - (2.0_f64 / (1.0 + 0.01 * 0.01)).sqrt()).abs()
                < 1e-12
        );
        assert!((calculate_gain("leaky_relu", Some(0.2))? - (2.0_f64 / 1.04).sqrt()).abs() < 1e-12);
        let large_slope_gain = calculate_gain("leaky_relu", Some(1e200))?;
        assert!(large_slope_gain.is_finite() && large_slope_gain > 0.0);
        let expected_large_gain = SQRT_2 * 1e-200;
        assert!((large_slope_gain - expected_large_gain).abs() <= expected_large_gain * 1e-12);
        assert!((calculate_gain("selu", None)? - 0.75).abs() < 1e-12);
        assert!(matches!(
            calculate_gain("unknown", None),
            Err(FireError::InvalidArgument(_))
        ));
        Ok(())
    }

    #[test]
    fn constant_uniform_normal_xavier_kaiming_work_on_requires_grad() -> FireResult<()> {
        let mut gen = Generator::new(42);
        let w = Tensor::zeros(&[32, 16], DType::F32, Device::Cpu)?.with_requires_grad(true);

        ones_(&w)?;
        assert!(w.to_f32_vec()?.iter().all(|&x| (x - 1.0).abs() < 1e-6));

        zeros_(&w)?;
        assert!(w.to_f32_vec()?.iter().all(|&x| x == 0.0));

        constant_(&w, -2.5)?;
        assert!(w.to_f32_vec()?.iter().all(|&x| (x + 2.5).abs() < 1e-6));

        uniform_(&w, -0.5, 0.25, Some(&mut gen))?;
        assert!(w.to_f32_vec()?.iter().all(|&x| (-0.5..=0.25).contains(&x)));

        xavier_uniform_(&w, 1.0, Some(&mut gen))?;
        let xav_bound = (6.0 / 48.0_f64).sqrt() as f32 + 1e-6;
        assert!(w.to_f32_vec()?.iter().all(|&x| x.abs() <= xav_bound));

        xavier_normal_(&w, 1.0, Some(&mut gen))?;
        assert!(w.to_f32_vec()?.iter().all(|x| x.is_finite()));

        kaiming_uniform_(&w, 0.0, "fan_in", "relu", Some(&mut gen))?;
        let k_bound = (3.0_f64.sqrt() * SQRT_2 / 4.0) as f32 + 1e-6;
        assert!(w.to_f32_vec()?.iter().all(|&x| x.abs() <= k_bound));

        kaiming_normal_(&w, 0.2, "fan_out", "leaky_relu", Some(&mut gen))?;
        assert!(w.to_f32_vec()?.iter().all(|x| x.is_finite()));

        assert!(matches!(
            kaiming_uniform_(&w, 0.0, "bad_mode", "relu", Some(&mut gen)),
            Err(FireError::InvalidArgument(_))
        ));
        Ok(())
    }

    #[test]
    fn trunc_normal_bounds_and_statistics() -> FireResult<()> {
        let mut gen = Generator::new(7);
        let t = Tensor::zeros(&[4096], DType::F64, Device::Cpu)?.with_requires_grad(true);
        trunc_normal_(&t, 0.5, 0.25, 0.0, 1.0, Some(&mut gen))?;
        let vals = t.to_f64_vec()?;
        assert!(vals.iter().all(|&x| (0.0..=1.0).contains(&x)));
        let mean: f64 = vals.iter().sum::<f64>() / vals.len() as f64;
        assert!((mean - 0.5).abs() < 0.03);
        assert!(matches!(
            trunc_normal_(&t, 0.0, 0.0, -1.0, 1.0, Some(&mut gen)),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            trunc_normal_(&t, 0.0, 1.0, 2.0, 1.0, Some(&mut gen)),
            Err(FireError::InvalidArgument(_))
        ));

        // Wide finite uniform span must not overflow `high - low` into +inf/NaN.
        let wide = Tensor::zeros(&[64], DType::F64, Device::Cpu)?;
        uniform_(&wide, -f64::MAX, f64::MAX, Some(&mut gen))?;
        assert!(wide
            .to_f64_vec()?
            .iter()
            .all(|&x| x.is_finite() && (-f64::MAX..=f64::MAX).contains(&x)));

        // Large finite std > f64::MAX / SQRT_2 must not overflow `std * SQRT_2` to +inf * 0 = NaN.
        let large_std = Tensor::zeros(&[64], DType::F64, Device::Cpu)?;
        trunc_normal_(&large_std, 0.0, f64::MAX, -1.0, 1.0, Some(&mut gen))?;
        assert!(large_std
            .to_f64_vec()?
            .iter()
            .all(|&x| x.is_finite() && (-1.0..=1.0).contains(&x)));
        trunc_normal_(
            &large_std,
            0.0,
            f64::MAX * 0.8,
            -1.0e307,
            1.0e307,
            Some(&mut gen),
        )?;
        let large_vals = large_std.to_f64_vec()?;
        assert!(large_vals
            .iter()
            .all(|&x| x.is_finite() && (-1.0e307..=1.0e307).contains(&x)));
        assert!(large_vals.iter().any(|&x| x.abs() < 0.9e307));
        Ok(())
    }

    #[test]
    fn trunc_normal_piecewise_erf_boundaries_do_not_panic() -> FireResult<()> {
        let mut gen = Generator::new(19);
        let boundary_pairs = [
            (0.0, 1.0, 2.1213203435596424, 2.121320343559643),
            (0.0, 1.0, 2.121320343559635, 2.1213203435596357),
            (0.0, 1.0, -0.7071067811865461, -0.707106781186546),
        ];
        for (mean, std, a, b) in boundary_pairs {
            assert!(a < b);
            let t = Tensor::zeros(&[64], DType::F64, Device::Cpu)?;
            trunc_normal_(&t, mean, std, a, b, Some(&mut gen))?;
            let vals = t.to_f64_vec()?;
            assert!(vals.iter().all(|&x| x.is_finite() && (a..=b).contains(&x)));
        }
        Ok(())
    }

    #[test]
    fn orthogonal_eye_dirac_sparse_match_pytorch() -> FireResult<()> {
        let mut gen = Generator::new(123);

        // Tall matrix: Q^T Q = gain^2 I
        let tall = Tensor::zeros(&[6, 4], DType::F64, Device::Cpu)?.with_requires_grad(true);
        orthogonal_(&tall, 2.0, Some(&mut gen))?;
        let qtq = tall.t()?.matmul(&tall)?.to_f64_vec()?;
        for r in 0..4 {
            for c in 0..4 {
                let exp = if r == c { 4.0 } else { 0.0 };
                assert!((qtq[r * 4 + c] - exp).abs() < 1e-10);
            }
        }

        // Wide 4D conv tensor flattened to [3, 12]: Q Q^T = I
        let wide = Tensor::zeros(&[3, 2, 2, 3], DType::F64, Device::Cpu)?;
        orthogonal_(&wide, 1.0, Some(&mut gen))?;
        let flat = wide.reshape(&[3, 12])?;
        let qqt = flat.matmul(&flat.t()?)?.to_f64_vec()?;
        for r in 0..3 {
            for c in 0..3 {
                let exp = if r == c { 1.0 } else { 0.0 };
                assert!((qqt[r * 3 + c] - exp).abs() < 1e-10);
            }
        }

        // eye_ on rectangular matrix
        let rect = Tensor::ones(&[3, 5], DType::F32, Device::Cpu)?.with_requires_grad(true);
        eye_(&rect)?;
        let ev = rect.to_f32_vec()?;
        for r in 0..3 {
            for c in 0..5 {
                let exp = if r == c { 1.0 } else { 0.0 };
                assert!((ev[r * 5 + c] - exp).abs() < 1e-6);
            }
        }

        // dirac_ with groups=2 on 4D [4, 2, 3, 3]
        let conv_w = Tensor::ones(&[4, 2, 3, 3], DType::F32, Device::Cpu)?;
        dirac_(&conv_w, 2)?;
        let dv = conv_w.to_f32_vec()?;
        let mut ones_count = 0usize;
        for oc in 0..4 {
            for ic in 0..2 {
                for kh in 0..3 {
                    for kw in 0..3 {
                        let idx = ((oc * 2 + ic) * 3 + kh) * 3 + kw;
                        let is_center = kh == 1 && kw == 1;
                        let expected_one = is_center && (oc % 2 == ic);
                        if expected_one {
                            assert!((dv[idx] - 1.0).abs() < 1e-6);
                            ones_count += 1;
                        } else {
                            assert_eq!(dv[idx], 0.0);
                        }
                    }
                }
            }
        }
        assert_eq!(ones_count, 4);

        // sparse_: ceil(0.35 * 10) = 4 zeros per column
        let sp = Tensor::zeros(&[10, 6], DType::F32, Device::Cpu)?;
        sparse_(&sp, 0.35, 0.5, Some(&mut gen))?;
        let sv = sp.to_f32_vec()?;
        for c in 0..6 {
            let zeros_in_col = (0..10).filter(|&r| sv[r * 6 + c] == 0.0).count();
            assert_eq!(zeros_in_col, 4);
        }

        // Meta device support
        let meta = Tensor::zeros(&[4, 4], DType::F32, Device::Meta)?;
        orthogonal_(&meta, 1.0, Some(&mut gen))?;
        eye_(&meta)?;
        sparse_(&meta, 0.5, 0.01, Some(&mut gen))?;
        Ok(())
    }
}
