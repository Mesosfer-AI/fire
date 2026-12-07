//! Pure-Rust high-precision special functions (`lgamma`, `digamma`, `trigamma`, `betaln`,
//! `erfinv`, `ndtri`) and differentiable tensor wrappers for probability distributions.

use std::f64::consts::{FRAC_1_SQRT_2, PI};

use fire_backend::cpu::elementwise::{erf_f64, erfc_f64};
use fire_tensor::custom_fn::apply_custom_function;
use fire_tensor::{no_grad, Tensor};
use fire_types::{finfo, DType, Device, FireError, FireResult, Generator, Shape};

/// Euler-Mascheroni constant $\gamma \approx 0.5772156649015329$.
pub const EULER_GAMMA: f64 = std::f64::consts::EULER_GAMMA;

/// $\sqrt{\pi}$.
const SQRT_PI: f64 = 1.772_453_850_905_516;

/// $\sqrt{2\pi}$.
const SQRT_2PI: f64 = 2.506_628_274_631_000_7;

/// $\frac{1}{2} \ln(2\pi)$.
const HALF_LN_2PI: f64 = 0.918_938_533_204_672_7;

/// Lanczos approximation parameter $g = 7$ with $n = 9$ double-precision coefficients
/// (Paul Godfrey), giving $< 10^{-14}$ accuracy across the real domain.
const LANCZOS_G: f64 = 7.0;
const LANCZOS_COEFFS: [f64; 9] = [
    0.999_999_999_999_809_9,
    676.520_368_121_885_1,
    -1_259.139_216_722_402_8,
    771.323_428_777_653_1,
    -176.615_029_162_140_6,
    12.507_343_278_686_905,
    -0.138_571_095_265_720_12,
    9.984_369_578_019_572e-6,
    1.505_632_735_149_311_6e-7,
];

/// Computes $\ln|\Gamma(x)|$ to $< 10^{-14}$ accuracy using the Lanczos ($g=7, n=9$)
/// approximation and Euler's reflection formula for $x < 0.5$.
pub fn lgamma_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x.is_infinite() {
        return f64::INFINITY;
    }
    if x == 1.0 || x == 2.0 {
        return 0.0;
    }
    if x <= 0.0 && x == x.floor() {
        return f64::INFINITY;
    }
    if x < 0.5 {
        // Euler's reflection formula: Gamma(x) * Gamma(1 - x) = pi / sin(pi * x).
        // Reduce x mod 1 around the nearest integer to avoid range-reduction cancellation.
        let r = (x - x.round()).abs();
        let sin_pi_r = (PI * r).sin();
        if sin_pi_r == 0.0 {
            return f64::INFINITY;
        }
        return PI.ln() - sin_pi_r.ln() - lgamma_f64(1.0 - x);
    }

    let zm1 = x - 1.0;
    let mut acc = LANCZOS_COEFFS[0];
    for (i, &c) in LANCZOS_COEFFS.iter().enumerate().skip(1) {
        acc += c / (zm1 + i as f64);
    }
    let t = zm1 + LANCZOS_G + 0.5;
    HALF_LN_2PI + (zm1 + 0.5) * t.ln() - t + acc.ln()
}

/// Computes the digamma function $\psi(x) = \frac{d}{dx}\ln\Gamma(x)$ to $< 10^{-14}$ accuracy
/// using reflection for $x \le 0$, recurrence shift to $x \ge 10$, and the asymptotic Bernoulli series.
pub fn digamma_f64(mut x: f64) -> f64 {
    if x.is_nan() || x == f64::NEG_INFINITY {
        return f64::NAN;
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }
    if x <= 0.0 {
        if x == x.floor() {
            return f64::NAN;
        }
        // Reflection: psi(x) = psi(1 - x) - pi / tan(pi * x)
        let r = x - x.round();
        let cot_term = if r.abs() == 0.5 {
            0.0
        } else {
            PI / (PI * r).tan()
        };
        return digamma_f64(1.0 - x) - cot_term;
    }

    let mut result = 0.0;
    while x < 10.0 {
        result -= 1.0 / x;
        x += 1.0;
    }

    // Asymptotic expansion: psi(x) ~ ln(x) - 1/(2x) - sum_{k=1..8} B_{2k} / (2k * x^{2k})
    let inv_x = 1.0 / x;
    let inv_x2 = inv_x * inv_x;
    let series = inv_x2
        * (-1.0 / 12.0
            + inv_x2
                * (1.0 / 120.0
                    + inv_x2
                        * (-1.0 / 252.0
                            + inv_x2
                                * (1.0 / 240.0
                                    + inv_x2
                                        * (-1.0 / 132.0
                                            + inv_x2
                                                * (691.0 / 32_760.0
                                                    + inv_x2
                                                        * (-1.0 / 12.0
                                                            + inv_x2 * (3_617.0 / 8_160.0))))))));
    result + x.ln() - 0.5 * inv_x + series
}

/// Computes the trigamma function $\psi_1(x) = \frac{d}{dx}\psi(x)$ to $< 10^{-14}$ accuracy.
pub fn trigamma_f64(mut x: f64) -> f64 {
    if x.is_nan() || x == f64::NEG_INFINITY {
        return f64::NAN;
    }
    if x == f64::INFINITY {
        return 0.0;
    }
    if x <= 0.0 {
        if x == x.floor() {
            return f64::INFINITY;
        }
        let r = (x - x.round()).abs();
        let s = (PI * r).sin();
        return (PI / s) * (PI / s) - trigamma_f64(1.0 - x);
    }

    let mut result = 0.0;
    while x < 10.0 {
        result += 1.0 / (x * x);
        x += 1.0;
    }

    // Asymptotic expansion: psi'(x) ~ 1/x + 1/(2x^2) + sum_{k=1..8} B_{2k} / x^{2k+1}
    let inv_x = 1.0 / x;
    let inv_x2 = inv_x * inv_x;
    let series = inv_x
        * inv_x2
        * (1.0 / 6.0
            + inv_x2
                * (-1.0 / 30.0
                    + inv_x2
                        * (1.0 / 42.0
                            + inv_x2
                                * (-1.0 / 30.0
                                    + inv_x2
                                        * (5.0 / 66.0
                                            + inv_x2
                                                * (-691.0 / 2_730.0
                                                    + inv_x2
                                                        * (7.0 / 6.0
                                                            + inv_x2 * (-3_617.0 / 510.0))))))));
    result + inv_x + 0.5 * inv_x2 + series
}

/// Computes $\ln B(a, b) = \ln\Gamma(a) + \ln\Gamma(b) - \ln\Gamma(a + b)$.
#[inline]
pub fn betaln_f64(a: f64, b: f64) -> f64 {
    lgamma_f64(a) + lgamma_f64(b) - lgamma_f64(a + b)
}

/// Acklam rational initial approximation to $\Phi^{-1}(p)$ for $p \in (0, 1)$
/// (relative error $\le 1.15 \times 10^{-9}$).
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

/// Computes the standard normal inverse CDF $\Phi^{-1}(p)$ (`scipy.special.ndtri`) to $< 10^{-14}$
/// accuracy for $p \in (0, 1)$, returning $-\infty$ at $0$, $+\infty$ at $1$, and `NaN` outside $[0, 1]$.
pub fn ndtri_f64(p: f64) -> f64 {
    if p.is_nan() || !(0.0..=1.0).contains(&p) {
        return f64::NAN;
    }
    if p == 0.0 {
        return f64::NEG_INFINITY;
    }
    if p == 1.0 {
        return f64::INFINITY;
    }
    if p == 0.5 {
        return 0.0;
    }

    let mut x = ndtri_acklam(p);
    // Two Halley refinement steps on f(x) = Phi(x) - p = 0.
    // f'(x) = exp(-0.5*x^2) / sqrt(2*pi), f''(x)/f'(x) = -x.
    for _ in 0..2 {
        let err = if p <= 0.5 {
            0.5 * erfc_f64(-x * FRAC_1_SQRT_2) - p
        } else {
            (1.0 - p) - 0.5 * erfc_f64(x * FRAC_1_SQRT_2)
        };
        let half_x2 = 0.5 * x * x;
        let u = if half_x2 <= 700.0 {
            err * SQRT_2PI * half_x2.exp()
        } else {
            let s = (0.25 * x * x).exp();
            ((err * SQRT_2PI) * s) * s
        };
        if !u.is_finite() {
            break;
        }
        let denom = 1.0 + 0.5 * x * u;
        if denom == 0.0 || !denom.is_finite() {
            break;
        }
        x -= u / denom;
    }
    x
}

/// Computes the inverse error function $\operatorname{erfinv}(x)$ to $< 10^{-14}$ accuracy for
/// $x \in (-1, 1)$, returning $-\infty$ at $-1$, $+\infty$ at $+1$, and `NaN` outside $[-1, 1]$.
pub fn erfinv_f64(x: f64) -> f64 {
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
    // f'(y) = (2 / sqrt(pi)) * exp(-y^2), f''(y)/f'(y) = -2y.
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

/// Numerically stable scalar softplus $\ln(1 + e^x)$ supporting $\pm\infty$ without `NaN`.
#[inline]
pub(crate) fn softplus_f64(x: f64) -> f64 {
    if x.is_nan() {
        f64::NAN
    } else if x > 0.0 {
        x + (-x).exp().ln_1p()
    } else {
        x.exp().ln_1p()
    }
}

// ---------------------------------------------------------------------------
// Internal tensor & sampling helpers shared across distribution modules
// ---------------------------------------------------------------------------

/// Validates that `t` has a real floating-point dtype.
pub(crate) fn validate_float_tensor(op: &str, t: &Tensor) -> FireResult<()> {
    if !t.dtype().is_floating_point() {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: expected floating-point dtype, got {}",
            t.dtype()
        )));
    }
    Ok(())
}

/// Validates that two tensors share the same device and identical floating-point dtype.
pub(crate) fn validate_same_float_pair(op: &str, a: &Tensor, b: &Tensor) -> FireResult<()> {
    validate_float_tensor(op, a)?;
    validate_float_tensor(op, b)?;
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
    Ok(())
}

/// Validates and broadcasts a pair of floating-point tensors to their common broadcast shape.
pub(crate) fn broadcast_float_pair(
    op: &str,
    a: &Tensor,
    b: &Tensor,
) -> FireResult<(Tensor, Tensor)> {
    validate_same_float_pair(op, a, b)?;
    let out_shape = Shape::broadcast(a.shape(), b.shape())?;
    let a_exp = if a.shape() == &out_shape {
        a.clone()
    } else {
        a.expand(out_shape.dims())?
    };
    let b_exp = if b.shape() == &out_shape {
        b.clone()
    } else {
        b.expand(out_shape.dims())?
    };
    Ok((a_exp, b_exp))
}

/// Validates that no element of `t` is `NaN` (skipped on zero-byte `Meta` tensors).
pub(crate) fn validate_no_nan(op: &str, param: &str, t: &Tensor) -> FireResult<()> {
    if t.device() == Device::Meta || t.numel() == 0 {
        return Ok(());
    }
    let vals = t.to_f64_vec()?;
    if vals.iter().any(|v| v.is_nan()) {
        return Err(FireError::InvalidArgument(format!(
            "{op}: parameter '{param}' must not contain NaN"
        )));
    }
    Ok(())
}

/// Validates that every element of `t` is finite and strictly positive (`> 0`).
pub(crate) fn validate_positive_finite(op: &str, param: &str, t: &Tensor) -> FireResult<()> {
    if t.device() == Device::Meta || t.numel() == 0 {
        return Ok(());
    }
    let vals = t.to_f64_vec()?;
    if vals.iter().any(|&v| !v.is_finite() || v <= 0.0) {
        return Err(FireError::InvalidArgument(format!(
            "{op}: parameter '{param}' must be finite and strictly positive (> 0)"
        )));
    }
    Ok(())
}

/// Creates a 0-D scalar tensor of `val` matching `like`'s dtype and device.
#[inline]
pub(crate) fn scalar_like(val: f64, like: &Tensor) -> FireResult<Tensor> {
    Tensor::full_with_dtype(&[], val, like.dtype(), like.device())
}

/// Converts a flat slice of `f64` values into a `Tensor` of the requested `shape`, `dtype`, `device`.
pub(crate) fn f64_vec_to_tensor(
    vals: &[f64],
    shape: &[usize],
    dtype: DType,
    device: Device,
) -> FireResult<Tensor> {
    if device == Device::Meta {
        return Tensor::zeros(shape, dtype, Device::Meta);
    }
    match dtype {
        DType::F64 => Tensor::from_f64(vals, shape, device),
        DType::F32 => {
            let v32: Vec<f32> = vals.iter().map(|&v| v as f32).collect();
            Tensor::from_f32(&v32, shape, device)
        }
        other => no_grad(|| Tensor::from_f64(vals, shape, device)?.to_dtype(other)),
    }
}

/// Applies a pure scalar `f64 -> f64` function elementwise without autograd attachment.
pub(crate) fn map_unary_f64_raw(x: &Tensor, op: &str, f: fn(f64) -> f64) -> FireResult<Tensor> {
    validate_float_tensor(op, x)?;
    if x.device() == Device::Meta || x.numel() == 0 {
        return Tensor::zeros(x.dims(), x.dtype(), x.device());
    }
    let vals = x.to_f64_vec()?;
    let out: Vec<f64> = vals.into_iter().map(f).collect();
    f64_vec_to_tensor(&out, x.dims(), x.dtype(), x.device())
}

/// Computes `sample_shape + batch_shape + event_shape` with overflow checking.
pub(crate) fn extended_shape(
    sample_shape: &[usize],
    batch_shape: &[usize],
    event_shape: &[usize],
) -> FireResult<Shape> {
    let mut dims = Vec::with_capacity(sample_shape.len() + batch_shape.len() + event_shape.len());
    dims.extend_from_slice(sample_shape);
    dims.extend_from_slice(batch_shape);
    dims.extend_from_slice(event_shape);
    Shape::try_new(&dims)
}

/// Draws a uniform `f64` in `[0, 1)` with full 53-bit mantissa precision.
#[inline]
pub(crate) fn uniform_01_f64(rng: &mut Generator) -> f64 {
    ((rng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

/// Draws a uniform `f64` strictly in `(0, 1)` with 53-bit entropy (safe for `ln(u)` and `ln(1 - u)`).
#[inline]
pub(crate) fn uniform_open_01_f64(rng: &mut Generator) -> f64 {
    const STEP: f64 = 1.0 / ((1u64 << 53) as f64);
    let u = (((rng.next_u64() >> 11) as f64) + 0.5) * STEP;
    u.clamp(f64::MIN_POSITIVE, 1.0 - f64::EPSILON)
}

/// Draws a standard normal $N(0, 1)$ sample in full `f64` precision via Box-Muller.
#[inline]
pub(crate) fn normal_01_f64(rng: &mut Generator) -> f64 {
    let u1 = uniform_open_01_f64(rng);
    let u2 = uniform_open_01_f64(rng);
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

/// Draws a standard $\text{Gamma}(\alpha, 1)$ sample using Marsaglia-Tsang (2000) with the
/// $U^{1/\alpha}$ boost transformation for $\alpha < 1$.
pub(crate) fn sample_standard_gamma_f64(alpha: f64, rng: &mut Generator) -> f64 {
    if alpha < 1.0 {
        let g = sample_standard_gamma_f64(alpha + 1.0, rng);
        let u = uniform_open_01_f64(rng);
        return (g * u.powf(1.0 / alpha)).max(f64::MIN_POSITIVE);
    }

    let d = alpha - (1.0 / 3.0);
    let c = 1.0 / (9.0 * d).sqrt();
    loop {
        let x = normal_01_f64(rng);
        let v_root = 1.0 + c * x;
        if v_root <= 0.0 {
            continue;
        }
        let v = v_root * v_root * v_root;
        let u = uniform_open_01_f64(rng);
        let x2 = x * x;
        if u < 1.0 - 0.0331 * x2 * x2 {
            return (d * v).max(f64::MIN_POSITIVE);
        }
        if u.ln() < 0.5 * x2 + d * (1.0 - v + v.ln()) {
            return (d * v).max(f64::MIN_POSITIVE);
        }
    }
}

/// Generates a detached uniform tensor of `shape` in `dtype` on `device`.
///
/// When `open_interval` is `true`, values are clamped to `[finfo.tiny, 1 - finfo.eps]` so both
/// `log(u)` and `log1p(-u)` remain strictly finite for every supported floating-point dtype.
pub(crate) fn rand_tensor(
    shape: &[usize],
    dtype: DType,
    device: Device,
    rng: &mut Generator,
    open_interval: bool,
) -> FireResult<Tensor> {
    let shape_obj = Shape::try_new(shape)?;
    let numel = shape_obj.numel();
    if device == Device::Meta || numel == 0 {
        return Tensor::zeros(shape, dtype, device);
    }
    let info = finfo(dtype)?;
    let hi = 1.0 - info.eps;
    let lo = info.tiny;
    let mut vals = Vec::with_capacity(numel);
    for _ in 0..numel {
        let v = if open_interval {
            uniform_open_01_f64(rng).clamp(lo, hi)
        } else {
            uniform_01_f64(rng).min(hi)
        };
        vals.push(v);
    }
    no_grad(|| f64_vec_to_tensor(&vals, shape, dtype, device))
}

/// Generates a detached standard normal $N(0, 1)$ tensor of `shape` in `dtype` on `device`.
pub(crate) fn randn_tensor(
    shape: &[usize],
    dtype: DType,
    device: Device,
    rng: &mut Generator,
) -> FireResult<Tensor> {
    let shape_obj = Shape::try_new(shape)?;
    let numel = shape_obj.numel();
    if device == Device::Meta || numel == 0 {
        return Tensor::zeros(shape, dtype, device);
    }
    let mut vals = Vec::with_capacity(numel);
    for _ in 0..numel {
        vals.push(normal_01_f64(rng));
    }
    no_grad(|| f64_vec_to_tensor(&vals, shape, dtype, device))
}

/// Differentiable broadcasted `xlogy(x, y)` matching PyTorch `torch.xlogy`:
/// returns `0` when `x == 0` and `y` is not `NaN` (avoiding `0 * (-inf) = NaN`).
pub(crate) fn xlogy_tensor(x: &Tensor, y: &Tensor) -> FireResult<Tensor> {
    validate_same_float_pair("xlogy", x, y)?;
    let x_zero = x.eq_scalar(0.0)?;
    let y_not_nan = y.isnan()?.logical_not()?;
    let y_bad = y.le_scalar(0.0)?.logical_or(&y.isinf()?)?;
    let fix = x_zero.logical_and(&y_not_nan)?.logical_and(&y_bad)?;
    let one = scalar_like(1.0, y)?;
    let safe_y = Tensor::where_cond(&fix, &one, y)?;
    x.mul(&safe_y.log()?)
}

// ---------------------------------------------------------------------------
// Differentiable tensor wrappers for special functions
// ---------------------------------------------------------------------------

/// Elementwise differentiable $\ln|\Gamma(x)|$ with analytical $\psi(x)$ (`digamma`) backward.
pub fn lgamma_tensor(x: &Tensor) -> FireResult<Tensor> {
    let raw = map_unary_f64_raw(x, "lgamma_tensor", lgamma_f64)?;
    apply_custom_function(
        std::slice::from_ref(x),
        raw,
        std::slice::from_ref(x),
        |saved, grad_out| {
            let psi = digamma_tensor(&saved[0])?;
            Ok(vec![Some(grad_out.mul(&psi)?)])
        },
    )
}

/// Elementwise differentiable digamma $\psi(x)$ with analytical $\psi_1(x)$ (`trigamma`) backward.
pub fn digamma_tensor(x: &Tensor) -> FireResult<Tensor> {
    let raw = map_unary_f64_raw(x, "digamma_tensor", digamma_f64)?;
    apply_custom_function(
        std::slice::from_ref(x),
        raw,
        std::slice::from_ref(x),
        |saved, grad_out| {
            let tri = trigamma_tensor(&saved[0])?;
            Ok(vec![Some(grad_out.mul(&tri)?)])
        },
    )
}

/// Elementwise trigamma $\psi_1(x) = \frac{d}{dx}\psi(x)$.
pub fn trigamma_tensor(x: &Tensor) -> FireResult<Tensor> {
    map_unary_f64_raw(x, "trigamma_tensor", trigamma_f64)
}

/// Elementwise differentiable log-beta $\ln B(a, b) = \ln\Gamma(a) + \ln\Gamma(b) - \ln\Gamma(a + b)$.
pub fn betaln_tensor(a: &Tensor, b: &Tensor) -> FireResult<Tensor> {
    validate_same_float_pair("betaln_tensor", a, b)?;
    let la = lgamma_tensor(a)?;
    let lb = lgamma_tensor(b)?;
    let lab = lgamma_tensor(&a.add(b)?)?;
    la.add(&lb)?.sub(&lab)
}

/// Elementwise differentiable inverse error function $\operatorname{erfinv}(x)$ with analytical
/// derivative $\frac{\sqrt{\pi}}{2} \exp(\operatorname{erfinv}(x)^2)$.
pub fn erfinv_tensor(x: &Tensor) -> FireResult<Tensor> {
    let raw = map_unary_f64_raw(x, "erfinv_tensor", erfinv_f64)?;
    let saved_y = raw.clone();
    apply_custom_function(
        std::slice::from_ref(x),
        raw,
        std::slice::from_ref(&saved_y),
        |saved, grad_out| {
            let c = scalar_like(0.5 * SQRT_PI, grad_out)?;
            let deriv = saved[0].square()?.exp()?.mul(&c)?;
            Ok(vec![Some(grad_out.mul(&deriv)?)])
        },
    )
}

/// Elementwise differentiable standard normal inverse CDF $\Phi^{-1}(p)$ with analytical
/// derivative $\sqrt{2\pi} \exp(\frac{1}{2} \Phi^{-1}(p)^2)$.
pub fn ndtri_tensor(p: &Tensor) -> FireResult<Tensor> {
    let raw = map_unary_f64_raw(p, "ndtri_tensor", ndtri_f64)?;
    let saved_y = raw.clone();
    apply_custom_function(
        std::slice::from_ref(p),
        raw,
        std::slice::from_ref(&saved_y),
        |saved, grad_out| {
            let half = scalar_like(0.5, grad_out)?;
            let c = scalar_like(SQRT_2PI, grad_out)?;
            let deriv = saved[0].square()?.mul(&half)?.exp()?.mul(&c)?;
            Ok(vec![Some(grad_out.mul(&deriv)?)])
        },
    )
}

/// Elementwise differentiable numerically stable softplus $\ln(1 + e^x)$ with exact $\sigma(x)$ backward.
pub fn softplus_tensor(x: &Tensor) -> FireResult<Tensor> {
    let raw = map_unary_f64_raw(x, "softplus_tensor", softplus_f64)?;
    apply_custom_function(
        std::slice::from_ref(x),
        raw,
        std::slice::from_ref(x),
        |saved, grad_out| {
            let sig = saved[0].sigmoid()?;
            Ok(vec![Some(grad_out.mul(&sig)?)])
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use fire_tensor::{gradcheck, GradcheckConfig};

    #[test]
    fn lgamma_precision_reflection_and_edges() {
        let cases = [
            (1.0, 0.0),
            (2.0, 0.0),
            (3.0, 2.0_f64.ln()),
            (5.0, 24.0_f64.ln()),
            (10.0, 362_880.0_f64.ln()),
            (0.5, 0.5 * PI.ln()),
            (1.5, (0.5 * SQRT_PI).ln()),
            (2.5, (0.75 * SQRT_PI).ln()),
            (0.1, 2.252_712_651_734_206),
            (-0.5, (2.0 * SQRT_PI).ln()),
            (-1.5, (4.0 / 3.0 * SQRT_PI).ln()),
            (-2.5, (8.0 / 15.0 * SQRT_PI).ln()),
        ];
        for (x, exp) in cases {
            let got = lgamma_f64(x);
            assert!(
                (got - exp).abs() < 1e-14,
                "lgamma({x}): got {got:.16}, expected {exp:.16}, diff={}",
                (got - exp).abs()
            );
        }

        // Exact factorial sum for lgamma(100) = ln(99!) = 359.1342053695754...
        let expected_100: f64 = 359.134_205_369_575_4;
        let got_100 = lgamma_f64(100.0);
        let rel_err_100 = (got_100 - expected_100).abs() / expected_100.abs();
        assert!(
            rel_err_100 < 1e-14,
            "lgamma(100): got {got_100:.16}, expected {expected_100:.16}, rel_err={rel_err_100}"
        );

        // Reflection identity: lgamma(x) + lgamma(1 - x) = ln(pi / |sin(pi * x)|)
        for x in [-3.3, -1.7, -0.25, 0.01, 0.2, 0.49] {
            let lhs = lgamma_f64(x) + lgamma_f64(1.0 - x);
            let rhs = PI.ln() - (PI * x).sin().abs().ln();
            assert!(
                (lhs - rhs).abs() < 1e-13,
                "reflection failed at x={x}: {lhs} vs {rhs}"
            );
        }

        // Edge cases
        assert!(lgamma_f64(0.0).is_infinite() && lgamma_f64(0.0).is_sign_positive());
        assert!(lgamma_f64(-1.0).is_infinite() && lgamma_f64(-1.0).is_sign_positive());
        assert!(lgamma_f64(-5.0).is_infinite());
        assert!(lgamma_f64(f64::INFINITY).is_infinite());
        assert!(lgamma_f64(f64::NEG_INFINITY).is_infinite());
        assert!(lgamma_f64(f64::NAN).is_nan());
    }

    #[test]
    fn digamma_and_trigamma_precision() {
        assert!((digamma_f64(1.0) - (-EULER_GAMMA)).abs() < 1e-14);
        assert!((digamma_f64(2.0) - (1.0 - EULER_GAMMA)).abs() < 1e-14);
        assert!((digamma_f64(0.5) - (-EULER_GAMMA - 2.0 * 2.0_f64.ln())).abs() < 1e-14);

        let mut harmonic = 0.0;
        for n in 1..=20 {
            let exp = -EULER_GAMMA + harmonic;
            let got = digamma_f64(n as f64);
            assert!(
                (got - exp).abs() < 1e-14,
                "digamma({n}): got {got:.16}, expected {exp:.16}"
            );
            harmonic += 1.0 / (n as f64);
        }

        // Recurrence and reflection identities
        for x in [0.01, 0.3, 1.7, 5.5, 12.3, -0.7, -2.3] {
            let diff = digamma_f64(x + 1.0) - digamma_f64(x);
            assert!(
                (diff - 1.0 / x).abs() < 1e-12 * (1.0 + (1.0 / x).abs()),
                "digamma recurrence failed at x={x}"
            );
        }
        for x in [0.15, 0.37, 0.72, -1.25] {
            let lhs = digamma_f64(1.0 - x) - digamma_f64(x);
            let rhs = PI / (PI * x).tan();
            assert!(
                (lhs - rhs).abs() < 1e-13,
                "digamma reflection failed at {x}"
            );
        }

        assert!(digamma_f64(0.0).is_nan());
        assert!(digamma_f64(-2.0).is_nan());
        assert!(digamma_f64(f64::INFINITY).is_infinite());
        assert!(digamma_f64(f64::NEG_INFINITY).is_nan());
        assert!(digamma_f64(f64::NAN).is_nan());

        // Trigamma identities
        assert!((trigamma_f64(1.0) - PI * PI / 6.0).abs() < 1e-14);
        assert!((trigamma_f64(0.5) - PI * PI / 2.0).abs() < 1e-14);
        assert!((trigamma_f64(2.0) - (PI * PI / 6.0 - 1.0)).abs() < 1e-14);
        assert!((betaln_f64(0.5, 0.5) - PI.ln()).abs() < 1e-14);
        assert!((betaln_f64(2.0, 3.0) - (-12.0_f64.ln())).abs() < 1e-14);
    }

    #[test]
    fn ndtri_and_erfinv_precision_and_edges() {
        assert_eq!(ndtri_f64(0.5), 0.0);
        assert_eq!(ndtri_f64(0.0), f64::NEG_INFINITY);
        assert_eq!(ndtri_f64(1.0), f64::INFINITY);
        assert!(ndtri_f64(-0.01).is_nan());
        assert!(ndtri_f64(1.01).is_nan());
        assert!(ndtri_f64(f64::NAN).is_nan());

        assert!((ndtri_f64(0.975) - 1.959_963_984_540_054).abs() < 1e-14);
        assert!((ndtri_f64(0.025) + 1.959_963_984_540_054).abs() < 1e-14);

        for p in [
            1e-100,
            1e-20,
            1e-12,
            1e-6,
            0.001,
            0.02424,
            0.02426,
            0.25,
            0.75,
            0.97574,
            0.97576,
            1.0 - 1e-6,
            1.0 - 1e-12,
        ] {
            let z = ndtri_f64(p);
            let p_rt = if p <= 0.5 {
                0.5 * erfc_f64(-z * FRAC_1_SQRT_2)
            } else {
                1.0 - 0.5 * erfc_f64(z * FRAC_1_SQRT_2)
            };
            let rel_err = (p_rt - p).abs() / p.min(1.0 - p);
            assert!(
                rel_err < 1e-14,
                "ndtri roundtrip failed at p={p}: z={z}, p_rt={p_rt}, rel_err={rel_err}"
            );
        }

        assert_eq!(erfinv_f64(0.0), 0.0);
        assert_eq!(erfinv_f64(-1.0), f64::NEG_INFINITY);
        assert_eq!(erfinv_f64(1.0), f64::INFINITY);
        assert!(erfinv_f64(-1.01).is_nan());
        assert!(erfinv_f64(1.01).is_nan());
        assert!(erfinv_f64(f64::NAN).is_nan());

        for x in [
            -0.999_999_999_999,
            -0.99,
            -0.5,
            -1e-10,
            1e-10,
            0.5,
            0.99,
            0.999_999_999_999,
        ] {
            let y = erfinv_f64(x);
            let x_rt = erf_f64(y);
            let err = (x_rt - x).abs();
            assert!(
                err < 1e-14,
                "erfinv roundtrip failed at x={x}: y={y}, err={err}"
            );
        }
    }

    #[test]
    fn special_tensor_wrappers_gradcheck() -> FireResult<()> {
        let cfg = GradcheckConfig::default();

        let x =
            Tensor::from_f64(&[0.4, 1.5, 3.2, 8.5], &[4], Device::Cpu)?.with_requires_grad(true);
        gradcheck(|ins| lgamma_tensor(&ins[0]), &[&x], cfg)?;
        gradcheck(|ins| digamma_tensor(&ins[0]), &[&x], cfg)?;

        let a = Tensor::from_f64(&[0.7, 2.3], &[2], Device::Cpu)?.with_requires_grad(true);
        let b = Tensor::from_f64(&[1.4, 4.1], &[2], Device::Cpu)?.with_requires_grad(true);
        gradcheck(|ins| betaln_tensor(&ins[0], &ins[1]), &[&a, &b], cfg)?;

        let u = Tensor::from_f64(&[-0.7, 0.0, 0.65], &[3], Device::Cpu)?.with_requires_grad(true);
        gradcheck(|ins| erfinv_tensor(&ins[0]), &[&u], cfg)?;

        let p = Tensor::from_f64(&[0.15, 0.5, 0.88], &[3], Device::Cpu)?.with_requires_grad(true);
        gradcheck(|ins| ndtri_tensor(&ins[0]), &[&p], cfg)?;

        let s = Tensor::from_f64(&[-4.0, 0.0, 3.5], &[3], Device::Cpu)?.with_requires_grad(true);
        gradcheck(|ins| softplus_tensor(&ins[0]), &[&s], cfg)?;
        Ok(())
    }
}
