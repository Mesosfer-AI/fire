use fire_backend::{BinaryOp, UnaryOp};
use fire_types::{with_default_generator, DType, Device, FireError, FireResult, Generator};

use super::{encode_int_vec_tensor, int_dtype_bounds};
use crate::autograd::no_grad;
use crate::ops::validate_float_dtype;
use crate::tensor::factories::{encode_scalar, encode_scalar_i64};
use crate::tensor::{checked_byte_len, Tensor};

/// Executes `f` against `generator` if provided, otherwise against the process-wide default RNG.
fn with_opt_generator<R>(
    generator: Option<&mut Generator>,
    f: impl FnOnce(&mut Generator) -> FireResult<R>,
) -> FireResult<R> {
    match generator {
        Some(rng) => f(rng),
        None => with_default_generator(f),
    }
}

/// Uniform `f64` in `[0, 1)` with 53-bit precision.
#[inline]
fn next_uniform_f64(rng: &mut Generator) -> f64 {
    ((rng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

/// Open-interval uniform `f64` strictly in `(0, 1)`, bounded away from `0.0` and `1.0`.
#[inline]
fn next_open_uniform_f64(rng: &mut Generator) -> f64 {
    (((rng.next_u64() >> 12) as f64) + 0.5) * (1.0 / ((1u64 << 52) as f64))
}

/// Standard normal `N(0, 1)` sample in `f64` via Box-Muller transform.
#[inline]
fn next_normal_f64(rng: &mut Generator) -> f64 {
    let u1 = next_open_uniform_f64(rng);
    let u2 = next_uniform_f64(rng);
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

/// Uniform integer in `[low, high)` (caller ensures `low < high`).
#[inline]
fn sample_i64_range(rng: &mut Generator, low: i64, high: i64) -> i64 {
    rng.next_i64_range(low, high)
}

/// Converts a non-NaN `f64` lower clamp bound to an in-range `i64` using `ceil`.
#[inline]
fn clamp_int_lower_bound(v: f64, dtype_min: i64, dtype_max: i64) -> i64 {
    if v >= dtype_max as f64 {
        dtype_max
    } else if v <= dtype_min as f64 {
        dtype_min
    } else {
        (v.ceil() as i64).clamp(dtype_min, dtype_max)
    }
}

/// Converts a non-NaN `f64` upper clamp bound to an in-range `i64` using `floor`.
#[inline]
fn clamp_int_upper_bound(v: f64, dtype_min: i64, dtype_max: i64) -> i64 {
    if v >= dtype_max as f64 {
        dtype_max
    } else if v <= dtype_min as f64 {
        dtype_min
    } else {
        (v.floor() as i64).clamp(dtype_min, dtype_max)
    }
}

/// Resolves default upper bound and validates `[from, to)` for `Tensor::random_`.
fn resolve_random_bounds(dtype: DType, from: i64, to: Option<i64>) -> FireResult<(i64, i64)> {
    let (default_to, valid_range): (i64, Option<(i64, i64)>) = match dtype {
        DType::Bool => (2, Some((0, 1))),
        DType::U8 => (i64::from(u8::MAX) + 1, Some((0, i64::from(u8::MAX)))),
        DType::I8 => (
            i64::from(i8::MAX) + 1,
            Some((i64::from(i8::MIN), i64::from(i8::MAX))),
        ),
        DType::I16 => (
            i64::from(i16::MAX) + 1,
            Some((i64::from(i16::MIN), i64::from(i16::MAX))),
        ),
        DType::U16 => (i64::from(u16::MAX) + 1, Some((0, i64::from(u16::MAX)))),
        DType::I32 => (
            i64::from(i32::MAX) + 1,
            Some((i64::from(i32::MIN), i64::from(i32::MAX))),
        ),
        DType::U32 => (i64::from(u32::MAX) + 1, Some((0, i64::from(u32::MAX)))),
        DType::I64 => (i64::MAX, Some((i64::MIN, i64::MAX))),
        DType::U64 => (i64::MAX, Some((0, i64::MAX))),
        DType::F64 => ((1i64 << 53) + 1, None),
        DType::F32 => ((1i64 << 24) + 1, None),
        DType::F16 => ((1i64 << 11) + 1, None),
        DType::BF16 => ((1i64 << 8) + 1, None),
        DType::F8E4M3Fn => ((1i64 << 4) + 1, None),
        DType::F8E5M2 => ((1i64 << 3) + 1, None),
        DType::Complex64 | DType::Complex128 => {
            return Err(FireError::DTypeMismatch(format!(
                "random_: unsupported complex dtype {dtype}"
            )));
        }
    };

    let hi = to.unwrap_or(default_to);
    if from >= hi {
        return Err(FireError::InvalidArgument(format!(
            "random_: expects from ({from}) < to ({hi})"
        )));
    }
    if let Some((min_v, max_v)) = valid_range {
        let last = hi - 1;
        if from < min_v || last > max_v {
            return Err(FireError::InvalidArgument(format!(
                "random_: range [{from}, {hi}) is out of bounds for {dtype} ([{min_v}, {max_v}])"
            )));
        }
    }
    Ok((from, hi))
}

impl Tensor {
    fn fill_f64_samples(
        &self,
        generator: Option<&mut Generator>,
        mut sample: impl FnMut(&mut Generator) -> f64,
    ) -> FireResult<Self> {
        self.ensure_no_internal_overlap()?;
        if self.device() == Device::Meta || self.numel() == 0 {
            self.storage().bump_version();
            return Ok(self.clone());
        }
        crate::record_host_fallback(self.device());
        let dt = self.dtype();
        let numel = self.numel();
        let byte_len = checked_byte_len(numel, dt)?;
        let bytes = with_opt_generator(generator, |rng| {
            let mut buf = Vec::with_capacity(byte_len);
            for _ in 0..numel {
                let v = sample(rng);
                let (pat, w) = encode_scalar(v, dt);
                buf.extend_from_slice(&pat[..w]);
            }
            Ok(buf)
        })?;
        let tmp = Tensor::from_bytes(&bytes, self.dims(), dt, self.device())?;
        self.copy_(&tmp)?;
        Ok(self.clone())
    }

    fn clamp_impl(&self, op: &str, min: Option<f64>, max: Option<f64>) -> FireResult<Self> {
        self.ensure_surface_inplace_allowed(op)?;
        if min.is_none() && max.is_none() {
            return Err(FireError::InvalidArgument(format!(
                "{op}: requires at least one of min or max"
            )));
        }
        if self.dtype().is_integer() {
            if min.is_some_and(f64::is_nan) || max.is_some_and(f64::is_nan) {
                return Err(FireError::InvalidArgument(format!(
                    "{op}: NaN clamp bound is not supported for integer dtype {}",
                    self.dtype()
                )));
            }
            let (dtype_min, dtype_max) = int_dtype_bounds(self.dtype(), op)?;
            let lo = min.map(|v| clamp_int_lower_bound(v, dtype_min, dtype_max));
            let hi = max.map(|v| clamp_int_upper_bound(v, dtype_min, dtype_max));
            if let Device::Cuda(ord) = self.device() {
                if self.rank() <= 8 && self.dtype() != DType::U64 {
                    self.ensure_no_internal_overlap()?;
                    if self.numel() == 0 {
                        self.storage().bump_version();
                        return Ok(self.clone());
                    }
                    let out = no_grad(|| -> FireResult<Tensor> {
                        let scalar_shape: &[usize] = if self.rank() == 0 { &[] } else { &[1] };
                        let mut cur = self.clone();
                        if let Some(l) = lo {
                            let l_t =
                                Tensor::full_i64(scalar_shape, l, self.dtype(), self.device())?;
                            cur = cur.cuda_int_binary(&l_t, BinaryOp::Maximum, ord)?;
                        }
                        if let Some(h) = hi {
                            let h_t =
                                Tensor::full_i64(scalar_shape, h, self.dtype(), self.device())?;
                            cur = cur.cuda_int_binary(&h_t, BinaryOp::Minimum, ord)?;
                        }
                        Ok(cur)
                    })?;
                    self.copy_(&out)?;
                    return Ok(self.clone());
                }
            }
            return self.int_unary_inplace(op, |mut v| {
                if let Some(l) = lo {
                    v = v.max(l);
                }
                if let Some(h) = hi {
                    v = v.min(h);
                }
                v
            });
        }
        validate_float_dtype(op, self)?;
        let out = no_grad(|| self.clamp(min, max))?;
        self.copy_(&out)?;
        Ok(self.clone())
    }

    /// In-place clamping to `[min, max]` (matching `torch.Tensor.clamp_`).
    pub fn clamp_(&self, min: Option<f64>, max: Option<f64>) -> FireResult<Self> {
        self.clamp_impl("clamp_", min, max)
    }

    /// In-place lower-bound clamping `self = max(self, min)` (matching `torch.Tensor.clamp_min_`).
    pub fn clamp_min_(&self, min: f64) -> FireResult<Self> {
        self.clamp_impl("clamp_min_", Some(min), None)
    }

    /// In-place upper-bound clamping `self = min(self, max)` (matching `torch.Tensor.clamp_max_`).
    pub fn clamp_max_(&self, max: f64) -> FireResult<Self> {
        self.clamp_impl("clamp_max_", None, Some(max))
    }

    /// In-place floor `self = floor(self)`.
    pub fn floor_(&self) -> FireResult<Self> {
        self.unary_inplace(UnaryOp::Floor, "floor_")
    }

    /// In-place ceiling `self = ceil(self)`.
    pub fn ceil_(&self) -> FireResult<Self> {
        self.unary_inplace(UnaryOp::Ceil, "ceil_")
    }

    /// In-place IEEE round-half-to-even `self = round(self)`.
    pub fn round_(&self) -> FireResult<Self> {
        self.unary_inplace(UnaryOp::Round, "round_")
    }

    /// In-place truncation toward zero `self = trunc(self)`.
    pub fn trunc_(&self) -> FireResult<Self> {
        self.unary_inplace(UnaryOp::Trunc, "trunc_")
    }

    /// Fills the main diagonal of a tensor with `rank >= 2` in place with `fill_value`
    /// (wrapping tall 2-D matrices when `wrap == true`), matching `torch.Tensor.fill_diagonal_`.
    pub fn fill_diagonal_(&self, fill_value: f64, wrap: bool) -> FireResult<Self> {
        self.ensure_surface_inplace_allowed("fill_diagonal_")?;
        if self.rank() < 2 {
            return Err(FireError::InvalidArgument(format!(
                "fill_diagonal_: input must have at least 2 dimensions, got shape {}",
                self.shape()
            )));
        }
        if self.rank() > 2 {
            let first = self.dims()[0];
            if self.dims().iter().any(|&d| d != first) {
                return Err(FireError::InvalidArgument(format!(
                    "fill_diagonal_: all dimensions of >2D input must be equal, got shape {}",
                    self.shape()
                )));
            }
        }
        let out_buf =
            no_grad(|| self.with_view(|vx| fire_backend::run_fill_diagonal(vx, fill_value, wrap)))?;
        let out = Tensor::from_storage_buffer(out_buf, self.shape().clone(), self.dtype());
        self.copy_(&out)?;
        Ok(self.clone())
    }

    /// Out-of-place multi-tensor indexed assignment or accumulation, matching `torch.index_put`.
    ///
    /// Validates `1 <= indices.len() <= self.rank()`, broadcasts index tensors and `values`,
    /// checks index bounds (`FireError::OutOfBounds`), and attaches reverse-mode autograd.
    pub fn index_put(
        &self,
        indices: &[Tensor],
        values: &Tensor,
        accumulate: bool,
    ) -> FireResult<Self> {
        if indices.is_empty() {
            return Err(FireError::InvalidArgument(
                "index_put: expected at least one index tensor".into(),
            ));
        }
        self.adv_index_put(indices, values, accumulate)
    }

    /// In-place multi-tensor indexed assignment or accumulation, matching `torch.Tensor.index_put_`.
    pub fn index_put_(
        &self,
        indices: &[Tensor],
        values: &Tensor,
        accumulate: bool,
    ) -> FireResult<Self> {
        self.ensure_surface_inplace_allowed("index_put_")?;
        if indices.is_empty() {
            return Err(FireError::InvalidArgument(
                "index_put_: expected at least one index tensor".into(),
            ));
        }
        let out = no_grad(|| self.adv_index_put(indices, values, accumulate))?;
        self.copy_(&out)?;
        Ok(self.clone())
    }

    /// Fills `self` in place with independent `Bernoulli(p)` draws (`0` or `1`),
    /// matching `torch.Tensor.bernoulli_`.
    pub fn bernoulli_(&self, p: f64, generator: Option<&mut Generator>) -> FireResult<Self> {
        self.ensure_surface_inplace_allowed("bernoulli_")?;
        if self.dtype().is_complex() {
            return Err(FireError::DTypeMismatch(format!(
                "bernoulli_: unsupported complex dtype {}",
                self.dtype()
            )));
        }
        if !p.is_finite() || !(0.0..=1.0).contains(&p) {
            return Err(FireError::InvalidArgument(format!(
                "bernoulli_: probability p must be finite and in [0, 1], got {p}"
            )));
        }
        self.fill_f64_samples(generator, |rng| {
            if p <= 0.0 {
                0.0
            } else if p >= 1.0 || next_uniform_f64(rng) < p {
                1.0
            } else {
                0.0
            }
        })
    }

    /// Fills `self` in place with `Exponential(lambd)` draws `-ln(1 - u) / lambd` (`lambd > 0`),
    /// matching `torch.Tensor.exponential_`.
    pub fn exponential_(&self, lambd: f64, generator: Option<&mut Generator>) -> FireResult<Self> {
        self.ensure_surface_inplace_allowed("exponential_")?;
        validate_float_dtype("exponential_", self)?;
        if !lambd.is_finite() || lambd <= 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "exponential_: lambd must be finite and > 0.0, got {lambd}"
            )));
        }
        self.fill_f64_samples(generator, |rng| {
            let u = next_open_uniform_f64(rng);
            -(1.0 - u).ln() / lambd
        })
    }

    /// Fills `self` in place with `Cauchy(median, sigma)` draws
    /// `median + sigma * tan(pi * (u - 0.5))` (`sigma > 0`), matching `torch.Tensor.cauchy_`.
    pub fn cauchy_(
        &self,
        median: f64,
        sigma: f64,
        generator: Option<&mut Generator>,
    ) -> FireResult<Self> {
        self.ensure_surface_inplace_allowed("cauchy_")?;
        validate_float_dtype("cauchy_", self)?;
        if !median.is_finite() {
            return Err(FireError::InvalidArgument(format!(
                "cauchy_: median must be finite, got {median}"
            )));
        }
        if !sigma.is_finite() || sigma <= 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "cauchy_: sigma must be finite and > 0.0, got {sigma}"
            )));
        }
        self.fill_f64_samples(generator, |rng| {
            let u = next_open_uniform_f64(rng);
            median + sigma * (std::f64::consts::PI * (u - 0.5)).tan()
        })
    }

    /// Fills `self` in place with `LogNormal(mean, std)` draws `exp(mean + std * z)` (`std >= 0`),
    /// matching `torch.Tensor.log_normal_`.
    pub fn log_normal_(
        &self,
        mean: f64,
        std: f64,
        generator: Option<&mut Generator>,
    ) -> FireResult<Self> {
        self.ensure_surface_inplace_allowed("log_normal_")?;
        validate_float_dtype("log_normal_", self)?;
        if !mean.is_finite() {
            return Err(FireError::InvalidArgument(format!(
                "log_normal_: mean must be finite, got {mean}"
            )));
        }
        if !std.is_finite() || std < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "log_normal_: std must be finite and >= 0.0, got {std}"
            )));
        }
        self.fill_f64_samples(generator, |rng| {
            let z = next_normal_f64(rng);
            (mean + std * z).exp()
        })
    }

    /// Fills `self` in place with 1-indexed `Geometric(p)` draws (`p` in `(0, 1]`),
    /// matching `torch.Tensor.geometric_`.
    pub fn geometric_(&self, p: f64, generator: Option<&mut Generator>) -> FireResult<Self> {
        self.ensure_surface_inplace_allowed("geometric_")?;
        if !self.dtype().is_floating_point() && !self.dtype().is_integer() {
            return Err(FireError::DTypeMismatch(format!(
                "geometric_: expected floating-point or integer dtype, got {}",
                self.dtype()
            )));
        }
        if !p.is_finite() || p <= 0.0 || p > 1.0 {
            return Err(FireError::InvalidArgument(format!(
                "geometric_: probability p must be finite and in (0, 1], got {p}"
            )));
        }
        self.ensure_no_internal_overlap()?;
        if self.device() == Device::Meta || self.numel() == 0 {
            self.storage().bump_version();
            return Ok(self.clone());
        }
        let log_1mp = if p < 1.0 { (-p).ln_1p() } else { 0.0 };
        if self.dtype().is_integer() {
            let (_, dtype_max) = int_dtype_bounds(self.dtype(), "geometric_")?;
            crate::record_host_fallback(self.device());
            let numel = self.numel();
            let vals = with_opt_generator(generator, |rng| {
                let mut out = Vec::with_capacity(numel);
                for _ in 0..numel {
                    let k = if p >= 1.0 {
                        1i64
                    } else {
                        let u = next_open_uniform_f64(rng);
                        let raw = ((1.0 - u).ln() / log_1mp).floor() + 1.0;
                        if raw >= dtype_max as f64 {
                            dtype_max
                        } else {
                            (raw as i64).clamp(1, dtype_max)
                        }
                    };
                    out.push(k);
                }
                Ok(out)
            })?;
            let tmp = encode_int_vec_tensor(&vals, self.dims(), self.dtype(), self.device())?;
            self.copy_(&tmp)?;
            return Ok(self.clone());
        }
        self.fill_f64_samples(generator, |rng| {
            if p >= 1.0 {
                1.0
            } else {
                let u = next_open_uniform_f64(rng);
                ((1.0 - u).ln() / log_1mp).floor() + 1.0
            }
        })
    }

    /// Fills `self` in place with discrete uniform integers sampled from `[from, to)`,
    /// matching `torch.Tensor.random_`.
    pub fn random_(
        &self,
        from: i64,
        to: Option<i64>,
        generator: Option<&mut Generator>,
    ) -> FireResult<Self> {
        self.ensure_surface_inplace_allowed("random_")?;
        let dt = self.dtype();
        let (lo, hi) = resolve_random_bounds(dt, from, to)?;
        self.ensure_no_internal_overlap()?;
        if self.device() == Device::Meta || self.numel() == 0 {
            self.storage().bump_version();
            return Ok(self.clone());
        }
        crate::record_host_fallback(self.device());
        let numel = self.numel();
        let byte_len = checked_byte_len(numel, dt)?;
        let bytes = with_opt_generator(generator, |rng| {
            let mut buf = Vec::with_capacity(byte_len);
            for _ in 0..numel {
                let v = sample_i64_range(rng, lo, hi);
                let (pat, w) = encode_scalar_i64(v, dt);
                buf.extend_from_slice(&pat[..w]);
            }
            Ok(buf)
        })?;
        let tmp = Tensor::from_bytes(&bytes, self.dims(), dt, self.device())?;
        self.copy_(&tmp)?;
        Ok(self.clone())
    }

    /// Detaches this tensor binding from the autograd graph in place while sharing storage
    /// (matching `torch.Tensor.detach_`).
    pub fn detach_(&mut self) -> &mut Self {
        *self = self.detach();
        self
    }
}
