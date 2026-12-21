use std::f64::consts::FRAC_1_SQRT_2;

use fire_backend::cpu::elementwise::{erf_f64, erfc_f64};
use fire_types::{finfo, DType, Device, FireError, FireResult, Shape};

use crate::autograd::no_grad;
use crate::ops::{
    comp_scan_bitwise, scalar_const_f64_like, special_windows, validate_float_dtype,
    validate_same_device,
};
use crate::tensor::factories::encode_scalar;
use crate::tensor::inplace_surface::{check_inplace_broadcast_shape, validate_int_scalar_f64};
use crate::tensor::{checked_byte_len, Tensor};

const SQRT_PI: f64 = 1.772_453_850_905_516;

/// Constructs a 0-D integer scalar tensor in `target_dtype` suitable for integer
/// `fmod_scalar_` / `remainder_scalar_`.
fn int_scalar_tensor_for_dtype(
    op: &str,
    s: f64,
    target_dtype: DType,
    device: Device,
) -> FireResult<Tensor> {
    let v = validate_int_scalar_f64(op, s, target_dtype)?;
    Tensor::full_i64(&[], v, target_dtype, device)
}

/// Aligns a real-valued RHS operand for float-only in-place binary operations.
fn align_float_rhs(op: &str, target_dtype: DType, other: &Tensor) -> FireResult<Tensor> {
    if other.dtype().is_floating_point() {
        Ok(other.clone())
    } else if other.dtype().is_integer() || other.dtype() == DType::Bool {
        other.to_dtype(target_dtype)
    } else {
        Err(FireError::DTypeMismatch(format!(
            "{op}: unsupported other dtype {}",
            other.dtype()
        )))
    }
}

/// Acklam rational initial approximation to the standard normal inverse CDF for `p` in `(0, 1)`.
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

/// High-precision inverse error function `erfinv(x)` (< 1e-14 error on `(-1, 1)`),
/// returning `-inf` at `-1`, `+inf` at `+1`, preserving `±0.0`, and `NaN` outside `[-1, 1]`.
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
        return x;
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

impl Tensor {
    fn fmod_or_remainder_inplace(
        &self,
        op: &str,
        other: &Tensor,
        is_remainder: bool,
    ) -> FireResult<()> {
        self.ensure_value_inplace_allowed(op, &[other])?;
        validate_same_device(op, self, other)?;
        if self.dtype() == DType::Bool
            || self.dtype().is_complex()
            || other.dtype().is_complex()
            || (!self.dtype().is_floating_point() && other.dtype() == DType::Bool)
        {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: unsupported dtypes ({}, {})",
                self.dtype(),
                other.dtype()
            )));
        }
        if self.dtype().is_integer() && other.dtype().is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: result dtype {} cannot be cast back to integer dtype {}",
                DType::promote(self.dtype(), other.dtype()),
                self.dtype()
            )));
        }
        check_inplace_broadcast_shape(op, self.shape(), other.shape())?;
        let out = no_grad(|| -> FireResult<Tensor> {
            let rhs = if self.dtype().is_floating_point() && other.dtype() == DType::Bool {
                other.to_dtype(self.dtype())?
            } else {
                other.clone()
            };
            if is_remainder {
                self.remainder(&rhs)
            } else {
                self.fmod(&rhs)
            }
        })?;
        self.write_back_inplace(op, &out)
    }

    fn fmod_or_remainder_scalar_inplace(
        &self,
        op: &str,
        s: f64,
        is_remainder: bool,
    ) -> FireResult<()> {
        self.ensure_value_inplace_allowed(op, &[])?;
        let dt = self.dtype();
        let out = no_grad(|| -> FireResult<Tensor> {
            let rhs = if dt.is_floating_point() {
                scalar_const_f64_like(s, self)?
            } else if dt.is_integer() {
                int_scalar_tensor_for_dtype(op, s, dt, self.device())?
            } else {
                return Err(FireError::DTypeMismatch(format!(
                    "{op}: unsupported dtype {dt}"
                )));
            };
            if is_remainder {
                self.remainder(&rhs)
            } else {
                self.fmod(&rhs)
            }
        })?;
        self.write_back_inplace(op, &out)
    }

    fn float_binary_inplace(
        &self,
        op: &str,
        other: &Tensor,
        f: fn(&Tensor, &Tensor) -> FireResult<Tensor>,
    ) -> FireResult<()> {
        self.ensure_value_inplace_allowed(op, &[other])?;
        validate_same_device(op, self, other)?;
        validate_float_dtype(op, self)?;
        check_inplace_broadcast_shape(op, self.shape(), other.shape())?;
        let out = no_grad(|| -> FireResult<Tensor> {
            let rhs = align_float_rhs(op, self.dtype(), other)?;
            f(self, &rhs)
        })?;
        self.write_back_inplace(op, &out)
    }

    /// In-place cumulative sum along `dim` (`torch.Tensor.cumsum_`).
    pub fn cumsum_(&self, dim: isize) -> FireResult<()> {
        self.ensure_value_inplace_allowed("cumsum_", &[])?;
        if self.dtype() == DType::Bool {
            return Err(FireError::DTypeMismatch(
                "cumsum_: result type Long can't be cast to the desired output type Bool".into(),
            ));
        }
        let out = no_grad(|| self.cumsum(dim))?;
        self.write_back_inplace("cumsum_", &out)
    }

    /// In-place cumulative product along `dim` (`torch.Tensor.cumprod_`).
    pub fn cumprod_(&self, dim: isize) -> FireResult<()> {
        self.ensure_value_inplace_allowed("cumprod_", &[])?;
        if self.dtype() == DType::Bool {
            return Err(FireError::DTypeMismatch(
                "cumprod_: result type Long can't be cast to the desired output type Bool".into(),
            ));
        }
        let out = no_grad(|| self.cumprod(dim))?;
        self.write_back_inplace("cumprod_", &out)
    }

    /// In-place sub-tensor `L_p` renormalization along `dim` capped at `maxnorm`
    /// (`torch.Tensor.renorm_`).
    pub fn renorm_(&self, p: f64, dim: isize, maxnorm: f64) -> FireResult<()> {
        self.ensure_value_inplace_allowed("renorm_", &[])?;
        let out = no_grad(|| crate::ops::longtail_ops::renorm(self, p, dim, maxnorm))?;
        self.write_back_inplace("renorm_", &out)
    }

    /// In-place replacement of `NaN`, `+Inf`, and `-Inf` with custom or dtype-default values
    /// (`torch.Tensor.nan_to_num_`).
    pub fn nan_to_num_(
        &self,
        nan: Option<f64>,
        posinf: Option<f64>,
        neginf: Option<f64>,
    ) -> FireResult<()> {
        self.ensure_value_inplace_allowed("nan_to_num_", &[])?;
        if self.dtype().is_complex() {
            let rv = no_grad(|| self.view_as_real())?;
            let limits = finfo(rv.dtype())?;
            let nan_v = nan.unwrap_or(0.0);
            let pos_v = posinf.unwrap_or(limits.max);
            let neg_v = neginf.unwrap_or(limits.min);
            let out = no_grad(|| rv.nan_to_num(nan_v, pos_v, neg_v))?;
            return rv.copy_(&out);
        }
        if !self.dtype().is_floating_point() {
            if self.has_internal_overlap() {
                return Err(FireError::InvalidArgument(
                    "unsupported operation: more than one element of the written-to tensor refers to a single memory location"
                        .into(),
                ));
            }
            self.storage().bump_version();
            return Ok(());
        }
        let limits = finfo(self.dtype())?;
        let nan_v = nan.unwrap_or(0.0);
        let pos_v = posinf.unwrap_or(limits.max);
        let neg_v = neginf.unwrap_or(limits.min);
        let out = no_grad(|| self.nan_to_num(nan_v, pos_v, neg_v))?;
        self.write_back_inplace("nan_to_num_", &out)
    }

    /// In-place two-argument arc tangent `self = atan2(self, other)` (`torch.Tensor.atan2_`).
    pub fn atan2_(&self, other: &Tensor) -> FireResult<()> {
        self.float_binary_inplace("atan2_", other, Tensor::atan2)
    }

    /// In-place C-style remainder `self = fmod(self, other)` (`torch.Tensor.fmod_`).
    pub fn fmod_(&self, other: &Tensor) -> FireResult<()> {
        self.fmod_or_remainder_inplace("fmod_", other, false)
    }

    /// In-place scalar C-style remainder `self = fmod(self, s)` (`torch.Tensor.fmod_(scalar)`).
    pub fn fmod_scalar_(&self, s: f64) -> FireResult<()> {
        self.fmod_or_remainder_scalar_inplace("fmod_", s, false)
    }

    /// In-place Python-style modulo `self = remainder(self, other)` (`torch.Tensor.remainder_`).
    pub fn remainder_(&self, other: &Tensor) -> FireResult<()> {
        self.fmod_or_remainder_inplace("remainder_", other, true)
    }

    /// In-place scalar Python-style modulo `self = remainder(self, s)`
    /// (`torch.Tensor.remainder_(scalar)`).
    pub fn remainder_scalar_(&self, s: f64) -> FireResult<()> {
        self.fmod_or_remainder_scalar_inplace("remainder_", s, true)
    }

    /// In-place `self = copysign(self, other)` (`torch.Tensor.copysign_`).
    pub fn copysign_(&self, other: &Tensor) -> FireResult<()> {
        self.float_binary_inplace("copysign_", other, comp_scan_bitwise::copysign)
    }

    /// In-place `self = nextafter(self, other)` (`torch.Tensor.nextafter_`).
    pub fn nextafter_(&self, other: &Tensor) -> FireResult<()> {
        self.float_binary_inplace("nextafter_", other, comp_scan_bitwise::nextafter)
    }

    /// In-place Euclidean hypotenuse `self = hypot(self, other)` (`torch.Tensor.hypot_`).
    pub fn hypot_(&self, other: &Tensor) -> FireResult<()> {
        self.float_binary_inplace("hypot_", other, comp_scan_bitwise::hypot)
    }

    /// In-place `self = self * 2^other` (`torch.Tensor.ldexp_`).
    pub fn ldexp_(&self, other: &Tensor) -> FireResult<()> {
        self.ensure_value_inplace_allowed("ldexp_", &[other])?;
        validate_same_device("ldexp_", self, other)?;
        validate_float_dtype("ldexp_", self)?;
        check_inplace_broadcast_shape("ldexp_", self.shape(), other.shape())?;
        let out = no_grad(|| comp_scan_bitwise::ldexp(self, other))?;
        self.write_back_inplace("ldexp_", &out)
    }

    /// In-place elementwise logit `self = ln(p / (1 - p))` with optional clamping `eps`
    /// (`torch.Tensor.logit_`).
    pub fn logit_(&self, eps: Option<f64>) -> FireResult<()> {
        self.ensure_value_inplace_allowed("logit_", &[])?;
        validate_float_dtype("logit_", self)?;
        let out = no_grad(|| special_windows::logit(self, eps))?;
        self.write_back_inplace("logit_", &out)
    }

    /// In-place modified Bessel function of the first kind, order 0 (`torch.Tensor.i0_`).
    pub fn i0_(&self) -> FireResult<()> {
        self.ensure_value_inplace_allowed("i0_", &[])?;
        validate_float_dtype("i0_", self)?;
        let out = no_grad(|| special_windows::i0(self))?;
        self.write_back_inplace("i0_", &out)
    }

    /// In-place inverse error function `self = erfinv(self)` (`torch.Tensor.erfinv_`).
    pub fn erfinv_(&self) -> FireResult<()> {
        self.ensure_value_inplace_allowed("erfinv_", &[])?;
        validate_float_dtype("erfinv_", self)?;
        if self.has_internal_overlap() {
            return Err(FireError::InvalidArgument(
                "unsupported operation: more than one element of the written-to tensor refers to a single memory location"
                    .into(),
            ));
        }
        if self.device() == Device::Meta || self.numel() == 0 {
            self.storage().bump_version();
            return Ok(());
        }
        crate::record_host_fallback(self.device());
        let dt = self.dtype();
        let vals = self.to_f64_vec()?;
        let byte_len = checked_byte_len(vals.len(), dt)?;
        let mut bytes = Vec::with_capacity(byte_len);
        for v in vals {
            let (pat, w) = encode_scalar(erfinv_f64(v), dt);
            bytes.extend_from_slice(&pat[..w]);
        }
        let out = Tensor::from_bytes(&bytes, self.dims(), dt, self.device())?;
        self.copy_(&out)
    }

    /// In-place digamma function `self = psi(self)` (`torch.Tensor.digamma_`).
    pub fn digamma_(&self) -> FireResult<()> {
        self.ensure_value_inplace_allowed("digamma_", &[])?;
        validate_float_dtype("digamma_", self)?;
        let out = no_grad(|| special_windows::digamma(self))?;
        self.write_back_inplace("digamma_", &out)
    }

    /// In-place log-gamma function `self = ln(|Gamma(self)|)` (`torch.Tensor.lgamma_`).
    pub fn lgamma_(&self) -> FireResult<()> {
        self.ensure_value_inplace_allowed("lgamma_", &[])?;
        validate_float_dtype("lgamma_", self)?;
        let out = no_grad(|| special_windows::lgamma(self))?;
        self.write_back_inplace("lgamma_", &out)
    }

    /// In-place polygamma function `self = psi^(n)(self)` for non-negative order `n`
    /// (`torch.Tensor.polygamma_`).
    pub fn polygamma_(&self, n: i64) -> FireResult<()> {
        self.ensure_value_inplace_allowed("polygamma_", &[])?;
        validate_float_dtype("polygamma_", self)?;
        let order = usize::try_from(n).map_err(|_| {
            FireError::InvalidArgument(format!("polygamma_: order n must be non-negative, got {n}"))
        })?;
        let out = no_grad(|| special_windows::polygamma(order, self))?;
        self.write_back_inplace("polygamma_", &out)
    }

    /// In-place `self = self * ln(other)` with `0` at `self == 0 && !isnan(other)`
    /// (`torch.Tensor.xlogy_`).
    pub fn xlogy_(&self, other: &Tensor) -> FireResult<()> {
        self.ensure_value_inplace_allowed("xlogy_", &[other])?;
        validate_same_device("xlogy_", self, other)?;
        validate_float_dtype("xlogy_", self)?;
        check_inplace_broadcast_shape("xlogy_", self.shape(), other.shape())?;
        let out = no_grad(|| -> FireResult<Tensor> {
            if other.dtype() == self.dtype() {
                special_windows::xlogy(self, other)
            } else if other.dtype().is_floating_point() {
                let dt = DType::promote(self.dtype(), other.dtype());
                let a = if self.dtype() == dt {
                    self.clone()
                } else {
                    self.to_dtype(dt)?
                };
                let b = if other.dtype() == dt {
                    other.clone()
                } else {
                    other.to_dtype(dt)?
                };
                special_windows::xlogy(&a, &b)
            } else if other.dtype().is_integer() || other.dtype() == DType::Bool {
                let b = other.to_dtype(self.dtype())?;
                special_windows::xlogy(self, &b)
            } else {
                Err(FireError::DTypeMismatch(format!(
                    "xlogy_: unsupported other dtype {}",
                    other.dtype()
                )))
            }
        })?;
        self.write_back_inplace("xlogy_", &out)
    }

    /// In-place matrix multiply-add `self = beta * self + alpha * (mat1 @ mat2)`
    /// (`torch.Tensor.addmm_`). Rejects shape expansion before mutating `self`.
    pub fn addmm_(&self, mat1: &Tensor, mat2: &Tensor, beta: f64, alpha: f64) -> FireResult<()> {
        self.ensure_value_inplace_allowed("addmm_", &[mat1, mat2])?;
        validate_same_device("addmm_", self, mat1)?;
        validate_same_device("addmm_", mat1, mat2)?;
        if mat1.rank() != 2 || mat2.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "addmm_: expected 2D mat1 and mat2, got {} and {}",
                mat1.shape(),
                mat2.shape()
            )));
        }
        if mat1.dims()[1] != mat2.dims()[0] {
            return Err(FireError::ShapeMismatch(format!(
                "addmm_: mat1 and mat2 shapes cannot be multiplied ({} and {})",
                mat1.shape(),
                mat2.shape()
            )));
        }
        let expected = Shape::try_new(&[mat1.dims()[0], mat2.dims()[1]])?;
        if *self.shape() != expected {
            return Err(FireError::ShapeMismatch(format!(
                "addmm_: output with shape {} doesn't match the broadcast shape {expected}",
                self.shape()
            )));
        }
        let out = no_grad(|| {
            let _amp = crate::ops::amp::AutocastGuard::disabled();
            self.addmm(mat1, mat2, beta, alpha)
        })?;
        self.write_back_inplace("addmm_", &out)
    }

    /// In-place batched matrix multiply-add `self = beta * self + alpha * (batch1 @ batch2)`
    /// (`torch.Tensor.baddbmm_`). Rejects shape expansion before mutating `self`.
    pub fn baddbmm_(
        &self,
        batch1: &Tensor,
        batch2: &Tensor,
        beta: f64,
        alpha: f64,
    ) -> FireResult<()> {
        self.ensure_value_inplace_allowed("baddbmm_", &[batch1, batch2])?;
        validate_same_device("baddbmm_", self, batch1)?;
        validate_same_device("baddbmm_", batch1, batch2)?;
        if batch1.rank() != 3 || batch2.rank() != 3 {
            return Err(FireError::ShapeMismatch(format!(
                "baddbmm_: expected 3D batch1 and batch2, got {} and {}",
                batch1.shape(),
                batch2.shape()
            )));
        }
        if batch1.dims()[0] != batch2.dims()[0] || batch1.dims()[2] != batch2.dims()[1] {
            return Err(FireError::ShapeMismatch(format!(
                "baddbmm_: batch1 {} and batch2 {} cannot be multiplied",
                batch1.shape(),
                batch2.shape()
            )));
        }
        let expected = Shape::try_new(&[batch1.dims()[0], batch1.dims()[1], batch2.dims()[2]])?;
        if *self.shape() != expected {
            return Err(FireError::ShapeMismatch(format!(
                "baddbmm_: output with shape {} doesn't match the broadcast shape {expected}",
                self.shape()
            )));
        }
        let out = no_grad(|| {
            let _amp = crate::ops::amp::AutocastGuard::disabled();
            self.baddbmm(batch1, batch2, beta, alpha)
        })?;
        self.write_back_inplace("baddbmm_", &out)
    }

    /// In-place matrix-vector multiply-add `self = beta * self + alpha * (mat @ vec)`
    /// (`torch.Tensor.addmv_`). Rejects shape expansion before mutating `self`.
    pub fn addmv_(&self, mat: &Tensor, vec: &Tensor, beta: f64, alpha: f64) -> FireResult<()> {
        self.ensure_value_inplace_allowed("addmv_", &[mat, vec])?;
        validate_same_device("addmv_", self, mat)?;
        validate_same_device("addmv_", mat, vec)?;
        if mat.rank() != 2 || vec.rank() != 1 {
            return Err(FireError::ShapeMismatch(format!(
                "addmv_: expected 2D mat and 1D vec, got {} and {}",
                mat.shape(),
                vec.shape()
            )));
        }
        if mat.dims()[1] != vec.dims()[0] {
            return Err(FireError::ShapeMismatch(format!(
                "addmv_: size mismatch between mat {} and vec {}",
                mat.shape(),
                vec.shape()
            )));
        }
        let expected = Shape::try_new(&[mat.dims()[0]])?;
        if *self.shape() != expected {
            return Err(FireError::ShapeMismatch(format!(
                "addmv_: output with shape {} doesn't match the broadcast shape {expected}",
                self.shape()
            )));
        }
        let out = no_grad(|| {
            let _amp = crate::ops::amp::AutocastGuard::disabled();
            self.addmv(mat, vec, beta, alpha)
        })?;
        self.write_back_inplace("addmv_", &out)
    }

    /// In-place summed batched matrix multiply-add
    /// `self = beta * self + alpha * sum_b(batch1[b] @ batch2[b])` (`torch.Tensor.addbmm_`).
    /// Rejects shape expansion before mutating `self`.
    pub fn addbmm_(
        &self,
        batch1: &Tensor,
        batch2: &Tensor,
        beta: f64,
        alpha: f64,
    ) -> FireResult<()> {
        self.ensure_value_inplace_allowed("addbmm_", &[batch1, batch2])?;
        validate_same_device("addbmm_", self, batch1)?;
        validate_same_device("addbmm_", batch1, batch2)?;
        if batch1.rank() != 3 || batch2.rank() != 3 {
            return Err(FireError::ShapeMismatch(format!(
                "addbmm_: expected 3D batch1 and batch2, got {} and {}",
                batch1.shape(),
                batch2.shape()
            )));
        }
        if batch1.dims()[0] != batch2.dims()[0] || batch1.dims()[2] != batch2.dims()[1] {
            return Err(FireError::ShapeMismatch(format!(
                "addbmm_: batch1 {} and batch2 {} cannot be multiplied",
                batch1.shape(),
                batch2.shape()
            )));
        }
        let expected = Shape::try_new(&[batch1.dims()[1], batch2.dims()[2]])?;
        if *self.shape() != expected {
            return Err(FireError::ShapeMismatch(format!(
                "addbmm_: output with shape {} doesn't match the broadcast shape {expected}",
                self.shape()
            )));
        }
        let out = no_grad(|| {
            let _amp = crate::ops::amp::AutocastGuard::disabled();
            self.addbmm(batch1, batch2, beta, alpha)
        })?;
        self.write_back_inplace("addbmm_", &out)
    }

    /// In-place outer-product multiply-add `self = beta * self + alpha * outer(vec1, vec2)`
    /// (`torch.Tensor.addr_`). Rejects shape expansion before mutating `self`.
    pub fn addr_(&self, vec1: &Tensor, vec2: &Tensor, beta: f64, alpha: f64) -> FireResult<()> {
        self.ensure_value_inplace_allowed("addr_", &[vec1, vec2])?;
        validate_same_device("addr_", self, vec1)?;
        validate_same_device("addr_", vec1, vec2)?;
        if vec1.rank() != 1 || vec2.rank() != 1 {
            return Err(FireError::ShapeMismatch(format!(
                "addr_: expected 1D vec1 and vec2, got {} and {}",
                vec1.shape(),
                vec2.shape()
            )));
        }
        let expected = Shape::try_new(&[vec1.dims()[0], vec2.dims()[0]])?;
        if *self.shape() != expected {
            return Err(FireError::ShapeMismatch(format!(
                "addr_: output with shape {} doesn't match the broadcast shape {expected}",
                self.shape()
            )));
        }
        let out = no_grad(|| {
            let _amp = crate::ops::amp::AutocastGuard::disabled();
            self.addr(vec1, vec2, beta, alpha)
        })?;
        self.write_back_inplace("addr_", &out)
    }
}
