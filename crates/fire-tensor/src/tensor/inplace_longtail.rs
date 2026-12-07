//! Wave 13 in-place view mutators (`squeeze_`, `unsqueeze_`, `transpose_`, `t_`, `swapaxes_`,
//! `swapdims_`) and extended value in-place `Tensor` mutation methods (structural, scan,
//! scatter/index reduction, bitwise, comparisons, logical, float/special math, and BLAS).
//!
//! Every in-place mutation follows PyTorch 2.x semantics:
//! 1. Rejects inference tensors mutated outside `inference_mode()`, read-only external buffers
//!    (for value mutators), views of `requires_grad` leaf tensors under grad mode, and for
//!    extended value mutators any `requires_grad` target or float/complex operand while
//!    `is_grad_enabled()`. View mutators (`squeeze_`..`swapdims_`) support differentiable non-leaf
//!    mutations while preserving `is_view`, `is_inference`, and `retains_grad`.
//! 2. Rejects broadcast shapes that would expand `self.shape()` with `FireError::ShapeMismatch`
//!    before mutating `self` or bumping its storage version.
//! 3. Computes updated values under `no_grad` (safe for self-aliasing because results materialize
//!    in a temporary buffer before copy-back), casts back to `self.dtype()` where PyTorch does
//!    (e.g. `eq_`..`ge_` and `logical_*_` write 0/1 in `self.dtype()`), writes back through both
//!    contiguous and strided views, and bumps `storage_version()` by exactly 1.

use std::f64::consts::FRAC_1_SQRT_2;

use fire_backend::cpu::elementwise::{erf_f64, erfc_f64};
use fire_backend::ScatterReduceMode;
use fire_types::{finfo, DType, Device, FireError, FireResult, Shape};

use crate::autograd::{is_grad_enabled, is_inference_mode, no_grad};
use crate::ops::{
    comp_scan_bitwise, scalar_const_f64_like, special_windows, validate_float_dtype,
    validate_same_device, CompareOp,
};
use crate::tensor::factories::encode_scalar;
use crate::tensor::inplace_surface::{check_inplace_broadcast_shape, validate_int_scalar_f64};
use crate::tensor::{checked_byte_len, Tensor};

const SQRT_PI: f64 = 1.772_453_850_905_516;

// ============================================================================
// Internal Helpers
// ============================================================================

/// Parses a PyTorch `scatter_reduce_` / `index_reduce_` reduction mode string.
fn parse_scatter_reduce_mode(op: &str, reduce: &str) -> FireResult<ScatterReduceMode> {
    match reduce.trim().to_ascii_lowercase().as_str() {
        "sum" => Ok(ScatterReduceMode::Sum),
        "prod" => Ok(ScatterReduceMode::Prod),
        "mean" => Ok(ScatterReduceMode::Mean),
        "amax" => Ok(ScatterReduceMode::Amax),
        "amin" => Ok(ScatterReduceMode::Amin),
        _ => Err(FireError::InvalidArgument(format!(
            "{op}: unsupported reduce mode '{reduce}' (expected 'sum', 'prod', 'mean', 'amax', or 'amin')"
        ))),
    }
}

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
    // ========================================================================
    // Internal Guards & Copy-Back Helpers
    // ========================================================================

    /// PyTorch 2.x guard for in-place view mutators (`squeeze_`, `unsqueeze_`, `transpose_`,
    /// `t_`, `swapaxes_`, `swapdims_`).
    fn ensure_view_mutator_allowed(&self, op: &str) -> FireResult<()> {
        if self.is_inference() && !is_inference_mode() {
            return Err(FireError::InvalidArgument(format!(
                "Inplace update to inference tensor outside InferenceMode is not allowed in {op}"
            )));
        }
        if is_grad_enabled() && self.is_leaf() && self.requires_grad() {
            return Err(FireError::InvalidArgument(format!(
                "a leaf Variable that requires grad is being used in an in-place operation ({op})"
            )));
        }
        if is_grad_enabled() && self.view_base_is_leaf_req_grad() {
            return Err(FireError::InvalidArgument(format!(
                "a view of a leaf Variable that requires grad is being used in an in-place operation ({op})"
            )));
        }
        Ok(())
    }

    /// Guards extended value in-place mutators against read-only storage, inference tensors
    /// outside `inference_mode()`, views of `requires_grad` leaves, and any `requires_grad`
    /// destination or float/complex RHS operand while `is_grad_enabled()` (so autograd is never
    /// silently corrupted or dropped).
    fn ensure_value_inplace_allowed(&self, op: &str, rhs_operands: &[&Tensor]) -> FireResult<()> {
        self.ensure_inplace_allowed(op)?;
        if is_grad_enabled() {
            for rhs in rhs_operands {
                if rhs.requires_grad() && rhs.dtype().supports_autograd() {
                    return Err(FireError::InvalidArgument(format!(
                        "{op}: in-place operation with a requires_grad operand is not allowed while grad is enabled"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Validates that `out.shape() == self.shape()`, casts `out` to `self.dtype()` under
    /// `no_grad()` when needed, and writes back into `self` (bumping `storage_version()` by 1).
    fn write_back_inplace(&self, op: &str, out: &Tensor) -> FireResult<()> {
        if out.shape() != self.shape() {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: output with shape {} doesn't match the broadcast shape {}",
                self.shape(),
                out.shape()
            )));
        }
        let aligned = if out.dtype() == self.dtype() {
            out.clone()
        } else {
            no_grad(|| out.to_dtype(self.dtype()))?
        };
        self.copy_(&aligned)
    }

    fn compare_inplace(&self, op: &str, cmp_op: CompareOp, other: &Tensor) -> FireResult<()> {
        self.ensure_value_inplace_allowed(op, &[other])?;
        validate_same_device(op, self, other)?;
        check_inplace_broadcast_shape(op, self.shape(), other.shape())?;
        let out = no_grad(|| self.compare(cmp_op, other))?;
        self.write_back_inplace(op, &out)
    }

    fn compare_scalar_inplace(&self, op: &str, cmp_op: CompareOp, s: f64) -> FireResult<()> {
        self.ensure_value_inplace_allowed(op, &[])?;
        let out = no_grad(|| match cmp_op {
            CompareOp::Eq => self.eq_scalar(s),
            CompareOp::Ne => self.ne_scalar(s),
            CompareOp::Lt => self.lt_scalar(s),
            CompareOp::Le => self.le_scalar(s),
            CompareOp::Gt => self.gt_scalar(s),
            CompareOp::Ge => self.ge_scalar(s),
        })?;
        self.write_back_inplace(op, &out)
    }

    fn bitwise_binary_inplace(
        &self,
        op: &str,
        other: &Tensor,
        allow_bool: bool,
        f: fn(&Tensor, &Tensor) -> FireResult<Tensor>,
    ) -> FireResult<()> {
        self.ensure_value_inplace_allowed(op, &[other])?;
        validate_same_device(op, self, other)?;
        let self_ok = self.dtype().is_integer() || (allow_bool && self.dtype() == DType::Bool);
        let other_ok = other.dtype().is_integer() || (allow_bool && other.dtype() == DType::Bool);
        if !self_ok || !other_ok {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: unsupported dtypes ({}, {})",
                self.dtype(),
                other.dtype()
            )));
        }
        if self.dtype() == DType::Bool && other.dtype().is_integer() {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: result dtype {} cannot be cast back to Bool",
                DType::promote(self.dtype(), other.dtype())
            )));
        }
        check_inplace_broadcast_shape(op, self.shape(), other.shape())?;
        let out = no_grad(|| f(self, other))?;
        self.write_back_inplace(op, &out)
    }

    fn bitwise_scalar_inplace(
        &self,
        op: &str,
        s: i64,
        allow_bool: bool,
        f: fn(&Tensor, i64) -> FireResult<Tensor>,
    ) -> FireResult<()> {
        self.ensure_value_inplace_allowed(op, &[])?;
        let self_ok = self.dtype().is_integer() || (allow_bool && self.dtype() == DType::Bool);
        if !self_ok {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: unsupported dtype {}",
                self.dtype()
            )));
        }
        if self.dtype() == DType::Bool && s != 0 && s != 1 {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: result type Long can't be cast to the desired output type Bool for scalar {s}"
            )));
        }
        let out = no_grad(|| f(self, s))?;
        self.write_back_inplace(op, &out)
    }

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

    // ========================================================================
    // 1. In-Place View Mutators (`&mut self -> FireResult<()>`)
    // ========================================================================

    /// In-place `squeeze_` removing all size-1 dimensions (when `dim` is `None`) or dimension `d`
    /// (when `dim` is `Some(d)`), bumping the shared storage version (`torch.Tensor.squeeze_`).
    pub fn squeeze_(&mut self, dim: Option<isize>) -> FireResult<()> {
        self.ensure_view_mutator_allowed("squeeze_")?;
        let next = match dim {
            Some(d) => self.squeeze_dim(d)?,
            None => self.squeeze()?,
        };
        self.apply_inplace_view_metadata(
            next.shape().clone(),
            next.strides().clone(),
            next.grad_fn(),
        )
    }

    /// In-place `unsqueeze_` inserting a size-1 dimension at `dim`, bumping the shared storage
    /// version (`torch.Tensor.unsqueeze_`).
    pub fn unsqueeze_(&mut self, dim: isize) -> FireResult<()> {
        self.ensure_view_mutator_allowed("unsqueeze_")?;
        let next = self.unsqueeze(dim)?;
        self.apply_inplace_view_metadata(
            next.shape().clone(),
            next.strides().clone(),
            next.grad_fn(),
        )
    }

    /// In-place `transpose_` swapping dimensions `dim0` and `dim1`, bumping the shared storage
    /// version (`torch.Tensor.transpose_`).
    pub fn transpose_(&mut self, dim0: isize, dim1: isize) -> FireResult<()> {
        self.ensure_view_mutator_allowed("transpose_")?;
        let next = self.transpose(dim0, dim1)?;
        self.apply_inplace_view_metadata(
            next.shape().clone(),
            next.strides().clone(),
            next.grad_fn(),
        )
    }

    /// In-place 2-D matrix transpose `t_` (no-op for rank <= 1, error for rank > 2), bumping the
    /// shared storage version (`torch.Tensor.t_`).
    pub fn t_(&mut self) -> FireResult<()> {
        self.ensure_view_mutator_allowed("t_")?;
        let next = self.t()?;
        self.apply_inplace_view_metadata(
            next.shape().clone(),
            next.strides().clone(),
            next.grad_fn(),
        )
    }

    /// In-place `swapaxes_` swapping `axis0` and `axis1`, bumping the shared storage version
    /// (`torch.Tensor.swapaxes_`).
    pub fn swapaxes_(&mut self, axis0: isize, axis1: isize) -> FireResult<()> {
        self.ensure_view_mutator_allowed("swapaxes_")?;
        let next = self.transpose(axis0, axis1)?;
        self.apply_inplace_view_metadata(
            next.shape().clone(),
            next.strides().clone(),
            next.grad_fn(),
        )
    }

    /// In-place `swapdims_` swapping `dim0` and `dim1`, bumping the shared storage version
    /// (`torch.Tensor.swapdims_`).
    pub fn swapdims_(&mut self, dim0: isize, dim1: isize) -> FireResult<()> {
        self.ensure_view_mutator_allowed("swapdims_")?;
        let next = self.transpose(dim0, dim1)?;
        self.apply_inplace_view_metadata(
            next.shape().clone(),
            next.strides().clone(),
            next.grad_fn(),
        )
    }

    // ========================================================================
    // 2. Structural / Reduction / Indexing Value In-Place Mutators
    // ========================================================================

    /// In-place lower-triangular zeroing below `diagonal` (`torch.Tensor.tril_`).
    pub fn tril_(&self, diagonal: isize) -> FireResult<()> {
        self.ensure_value_inplace_allowed("tril_", &[])?;
        let out = no_grad(|| self.tril(diagonal))?;
        self.write_back_inplace("tril_", &out)
    }

    /// In-place upper-triangular zeroing above `diagonal` (`torch.Tensor.triu_`).
    pub fn triu_(&self, diagonal: isize) -> FireResult<()> {
        self.ensure_value_inplace_allowed("triu_", &[])?;
        let out = no_grad(|| self.triu(diagonal))?;
        self.write_back_inplace("triu_", &out)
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

    /// In-place masked row-major scatter copying elements from `source` where `mask` is `true`
    /// (`torch.Tensor.masked_scatter_`).
    pub fn masked_scatter_(&self, mask: &Tensor, source: &Tensor) -> FireResult<()> {
        self.ensure_value_inplace_allowed("masked_scatter_", &[mask, source])?;
        validate_same_device("masked_scatter_", self, mask)?;
        validate_same_device("masked_scatter_", self, source)?;
        check_inplace_broadcast_shape("masked_scatter_", self.shape(), mask.shape())?;
        let out = no_grad(|| self.masked_scatter(mask, source))?;
        self.write_back_inplace("masked_scatter_", &out)
    }

    /// In-place scatter reduction (`"sum"`, `"prod"`, `"mean"`, `"amax"`, `"amin"`) along `dim`
    /// (`torch.Tensor.scatter_reduce_`).
    pub fn scatter_reduce_(
        &self,
        dim: isize,
        index: &Tensor,
        src: &Tensor,
        reduce: &str,
        include_self: bool,
    ) -> FireResult<()> {
        self.ensure_value_inplace_allowed("scatter_reduce_", &[src])?;
        let mode = parse_scatter_reduce_mode("scatter_reduce_", reduce)?;
        let out = no_grad(|| self.scatter_reduce(dim, index, src, mode, include_self))?;
        self.write_back_inplace("scatter_reduce_", &out)
    }

    /// In-place 1-D indexed slice reduction (`"sum"`, `"prod"`, `"mean"`, `"amax"`, `"amin"`)
    /// along `dim` (`torch.Tensor.index_reduce_`).
    pub fn index_reduce_(
        &self,
        dim: isize,
        index: &Tensor,
        source: &Tensor,
        reduce: &str,
        include_self: bool,
    ) -> FireResult<()> {
        self.ensure_value_inplace_allowed("index_reduce_", &[source])?;
        let mode = parse_scatter_reduce_mode("index_reduce_", reduce)?;
        let out = no_grad(|| self.index_reduce(dim, index, source, mode, include_self))?;
        self.write_back_inplace("index_reduce_", &out)
    }

    // ========================================================================
    // 3. Bitwise In-Place Mutators
    // ========================================================================

    /// In-place elementwise bitwise AND (`torch.Tensor.bitwise_and_`).
    pub fn bitwise_and_(&self, other: &Tensor) -> FireResult<()> {
        self.bitwise_binary_inplace("bitwise_and_", other, true, comp_scan_bitwise::bitwise_and)
    }

    /// In-place elementwise bitwise OR (`torch.Tensor.bitwise_or_`).
    pub fn bitwise_or_(&self, other: &Tensor) -> FireResult<()> {
        self.bitwise_binary_inplace("bitwise_or_", other, true, comp_scan_bitwise::bitwise_or)
    }

    /// In-place elementwise bitwise XOR (`torch.Tensor.bitwise_xor_`).
    pub fn bitwise_xor_(&self, other: &Tensor) -> FireResult<()> {
        self.bitwise_binary_inplace("bitwise_xor_", other, true, comp_scan_bitwise::bitwise_xor)
    }

    /// In-place elementwise bitwise NOT (`torch.Tensor.bitwise_not_`).
    pub fn bitwise_not_(&self) -> FireResult<()> {
        self.ensure_value_inplace_allowed("bitwise_not_", &[])?;
        let out = no_grad(|| comp_scan_bitwise::bitwise_not(self))?;
        self.write_back_inplace("bitwise_not_", &out)
    }

    /// In-place elementwise bitwise left shift `self <<= other`
    /// (`torch.Tensor.bitwise_left_shift_`).
    pub fn bitwise_left_shift_(&self, other: &Tensor) -> FireResult<()> {
        self.bitwise_binary_inplace(
            "bitwise_left_shift_",
            other,
            false,
            comp_scan_bitwise::bitwise_left_shift,
        )
    }

    /// In-place elementwise bitwise right shift `self >>= other`
    /// (`torch.Tensor.bitwise_right_shift_`).
    pub fn bitwise_right_shift_(&self, other: &Tensor) -> FireResult<()> {
        self.bitwise_binary_inplace(
            "bitwise_right_shift_",
            other,
            false,
            comp_scan_bitwise::bitwise_right_shift,
        )
    }

    /// In-place scalar bitwise AND `self &= s` (`torch.Tensor.bitwise_and_(scalar)`).
    pub fn bitwise_and_scalar_(&self, s: i64) -> FireResult<()> {
        self.bitwise_scalar_inplace(
            "bitwise_and_",
            s,
            true,
            comp_scan_bitwise::bitwise_and_scalar,
        )
    }

    /// In-place scalar bitwise OR `self |= s` (`torch.Tensor.bitwise_or_(scalar)`).
    pub fn bitwise_or_scalar_(&self, s: i64) -> FireResult<()> {
        self.bitwise_scalar_inplace("bitwise_or_", s, true, comp_scan_bitwise::bitwise_or_scalar)
    }

    /// In-place scalar bitwise XOR `self ^= s` (`torch.Tensor.bitwise_xor_(scalar)`).
    pub fn bitwise_xor_scalar_(&self, s: i64) -> FireResult<()> {
        self.bitwise_scalar_inplace(
            "bitwise_xor_",
            s,
            true,
            comp_scan_bitwise::bitwise_xor_scalar,
        )
    }

    /// In-place scalar bitwise left shift `self <<= s`
    /// (`torch.Tensor.bitwise_left_shift_(scalar)`).
    pub fn bitwise_left_shift_scalar_(&self, s: i64) -> FireResult<()> {
        self.bitwise_scalar_inplace(
            "bitwise_left_shift_",
            s,
            false,
            comp_scan_bitwise::bitwise_left_shift_scalar,
        )
    }

    /// In-place scalar bitwise right shift `self >>= s`
    /// (`torch.Tensor.bitwise_right_shift_(scalar)`).
    pub fn bitwise_right_shift_scalar_(&self, s: i64) -> FireResult<()> {
        self.bitwise_scalar_inplace(
            "bitwise_right_shift_",
            s,
            false,
            comp_scan_bitwise::bitwise_right_shift_scalar,
        )
    }

    // ========================================================================
    // 4. Comparisons & Logical In-Place Mutators (writing 0/1 in `self.dtype()`)
    // ========================================================================

    /// In-place elementwise equality `self = (self == other)` cast to `self.dtype()`
    /// (`torch.Tensor.eq_`).
    pub fn eq_(&self, other: &Tensor) -> FireResult<()> {
        self.compare_inplace("eq_", CompareOp::Eq, other)
    }

    /// In-place elementwise inequality `self = (self != other)` cast to `self.dtype()`
    /// (`torch.Tensor.ne_`).
    pub fn ne_(&self, other: &Tensor) -> FireResult<()> {
        self.compare_inplace("ne_", CompareOp::Ne, other)
    }

    /// In-place elementwise less-than `self = (self < other)` cast to `self.dtype()`
    /// (`torch.Tensor.lt_`).
    pub fn lt_(&self, other: &Tensor) -> FireResult<()> {
        self.compare_inplace("lt_", CompareOp::Lt, other)
    }

    /// In-place elementwise less-than-or-equal `self = (self <= other)` cast to `self.dtype()`
    /// (`torch.Tensor.le_`).
    pub fn le_(&self, other: &Tensor) -> FireResult<()> {
        self.compare_inplace("le_", CompareOp::Le, other)
    }

    /// In-place elementwise greater-than `self = (self > other)` cast to `self.dtype()`
    /// (`torch.Tensor.gt_`).
    pub fn gt_(&self, other: &Tensor) -> FireResult<()> {
        self.compare_inplace("gt_", CompareOp::Gt, other)
    }

    /// In-place elementwise greater-than-or-equal `self = (self >= other)` cast to `self.dtype()`
    /// (`torch.Tensor.ge_`).
    pub fn ge_(&self, other: &Tensor) -> FireResult<()> {
        self.compare_inplace("ge_", CompareOp::Ge, other)
    }

    /// In-place scalar equality `self = (self == s)` cast to `self.dtype()`
    /// (`torch.Tensor.eq_(scalar)`).
    pub fn eq_scalar_(&self, s: f64) -> FireResult<()> {
        self.compare_scalar_inplace("eq_", CompareOp::Eq, s)
    }

    /// In-place scalar inequality `self = (self != s)` cast to `self.dtype()`
    /// (`torch.Tensor.ne_(scalar)`).
    pub fn ne_scalar_(&self, s: f64) -> FireResult<()> {
        self.compare_scalar_inplace("ne_", CompareOp::Ne, s)
    }

    /// In-place scalar less-than `self = (self < s)` cast to `self.dtype()`
    /// (`torch.Tensor.lt_(scalar)`).
    pub fn lt_scalar_(&self, s: f64) -> FireResult<()> {
        self.compare_scalar_inplace("lt_", CompareOp::Lt, s)
    }

    /// In-place scalar less-than-or-equal `self = (self <= s)` cast to `self.dtype()`
    /// (`torch.Tensor.le_(scalar)`).
    pub fn le_scalar_(&self, s: f64) -> FireResult<()> {
        self.compare_scalar_inplace("le_", CompareOp::Le, s)
    }

    /// In-place scalar greater-than `self = (self > s)` cast to `self.dtype()`
    /// (`torch.Tensor.gt_(scalar)`).
    pub fn gt_scalar_(&self, s: f64) -> FireResult<()> {
        self.compare_scalar_inplace("gt_", CompareOp::Gt, s)
    }

    /// In-place scalar greater-than-or-equal `self = (self >= s)` cast to `self.dtype()`
    /// (`torch.Tensor.ge_(scalar)`).
    pub fn ge_scalar_(&self, s: f64) -> FireResult<()> {
        self.compare_scalar_inplace("ge_", CompareOp::Ge, s)
    }

    /// In-place elementwise logical AND cast to `self.dtype()` (`torch.Tensor.logical_and_`).
    pub fn logical_and_(&self, other: &Tensor) -> FireResult<()> {
        self.ensure_value_inplace_allowed("logical_and_", &[other])?;
        validate_same_device("logical_and_", self, other)?;
        check_inplace_broadcast_shape("logical_and_", self.shape(), other.shape())?;
        let out = no_grad(|| self.logical_and(other))?;
        self.write_back_inplace("logical_and_", &out)
    }

    /// In-place elementwise logical OR cast to `self.dtype()` (`torch.Tensor.logical_or_`).
    pub fn logical_or_(&self, other: &Tensor) -> FireResult<()> {
        self.ensure_value_inplace_allowed("logical_or_", &[other])?;
        validate_same_device("logical_or_", self, other)?;
        check_inplace_broadcast_shape("logical_or_", self.shape(), other.shape())?;
        let out = no_grad(|| self.logical_or(other))?;
        self.write_back_inplace("logical_or_", &out)
    }

    /// In-place elementwise logical XOR cast to `self.dtype()` (`torch.Tensor.logical_xor_`).
    pub fn logical_xor_(&self, other: &Tensor) -> FireResult<()> {
        self.ensure_value_inplace_allowed("logical_xor_", &[other])?;
        validate_same_device("logical_xor_", self, other)?;
        check_inplace_broadcast_shape("logical_xor_", self.shape(), other.shape())?;
        let out = no_grad(|| self.logical_xor(other))?;
        self.write_back_inplace("logical_xor_", &out)
    }

    /// In-place elementwise logical NOT cast to `self.dtype()` (`torch.Tensor.logical_not_`).
    pub fn logical_not_(&self) -> FireResult<()> {
        self.ensure_value_inplace_allowed("logical_not_", &[])?;
        let out = no_grad(|| self.logical_not())?;
        self.write_back_inplace("logical_not_", &out)
    }

    // ========================================================================
    // 5. Float & Special Math In-Place Mutators
    // ========================================================================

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

    // ========================================================================
    // 6. BLAS In-Place Mutators
    // ========================================================================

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

#[cfg(test)]
mod tests {
    use fire_types::{DType, Device, FireError, FireResult};

    use crate::autograd::{inference_mode, no_grad};
    use crate::tensor::Tensor;

    fn assert_close(label: &str, got: &[f32], expected: &[f32], tol: f32) {
        assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
        for (i, (&a, &b)) in got.iter().zip(expected).enumerate() {
            assert!(
                (a - b).abs() <= tol,
                "{label}[{i}]: got {a}, expected {b} (diff={}, tol={tol})",
                (a - b).abs()
            );
        }
    }

    #[test]
    fn view_mutators_semantics_version_and_autograd() -> FireResult<()> {
        let mut x = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[1, 2, 1, 3], Device::Cpu)?;
        let sid = x.storage_id();
        let v0 = x.storage_version();

        x.squeeze_(Some(0))?;
        assert_eq!(x.dims(), &[2, 1, 3]);
        assert_eq!(x.storage_id(), sid);
        assert_eq!(x.storage_version(), v0 + 1);

        x.squeeze_(None)?;
        assert_eq!(x.dims(), &[2, 3]);
        assert_eq!(x.storage_version(), v0 + 2);

        x.unsqueeze_(1)?;
        assert_eq!(x.dims(), &[2, 1, 3]);
        assert_eq!(x.storage_version(), v0 + 3);

        x.transpose_(0, 2)?;
        assert_eq!(x.dims(), &[3, 1, 2]);
        assert_eq!(x.storage_version(), v0 + 4);

        x.swapaxes_(0, 2)?;
        assert_eq!(x.dims(), &[2, 1, 3]);
        assert_eq!(x.storage_version(), v0 + 5);

        x.swapdims_(0, 1)?;
        assert_eq!(x.dims(), &[1, 2, 3]);
        assert_eq!(x.storage_version(), v0 + 6);

        // t_ rejects rank > 2 without bumping version.
        let v_err = x.storage_version();
        assert!(matches!(x.t_(), Err(FireError::ShapeMismatch(_))));
        assert_eq!(x.storage_version(), v_err);

        x.squeeze_(Some(0))?;
        x.t_()?;
        assert_eq!(x.dims(), &[3, 2]);
        assert_close(
            "t_",
            &x.to_f32_vec()?,
            &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0],
            1e-6,
        );

        // Leaf requires_grad rejected under grad enabled.
        let mut leaf =
            Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?.with_requires_grad(true);
        let lv0 = leaf.storage_version();
        assert!(matches!(leaf.t_(), Err(FireError::InvalidArgument(_))));
        assert_eq!(leaf.dims(), &[2, 2]);
        assert_eq!(leaf.storage_version(), lv0);

        // View of leaf requires_grad rejected under grad enabled.
        let mut leaf_view = leaf.narrow(0, 0, 1)?;
        assert!(matches!(
            leaf_view.squeeze_(Some(0)),
            Err(FireError::InvalidArgument(_))
        ));

        // Non-leaf requires_grad succeeds, preserves grad_fn, and flows backward accurately.
        let weights = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?;
        let mut y = leaf.mul(&weights)?;
        let yv0 = y.storage_version();
        y.transpose_(0, 1)?;
        assert_eq!(y.storage_version(), yv0 + 1);
        assert!(y.requires_grad());
        assert!(y.has_grad_fn());
        let mask = Tensor::from_f32(&[10.0, 20.0, 30.0, 40.0], &[2, 2], Device::Cpu)?;
        y.mul(&mask)?.sum_dims(&[], false)?.backward()?;
        let grad = leaf
            .grad()
            .ok_or_else(|| FireError::InvalidArgument("missing grad".into()))?;
        // y_T = [[1*l00, 3*l10], [2*l01, 4*l11]]; mask = [[10, 20], [30, 40]]
        // dl00 = 10, dl01 = 60, dl10 = 60, dl11 = 160
        assert_close(
            "view_mutator_grad",
            &grad.to_f32_vec()?,
            &[10.0, 60.0, 60.0, 160.0],
            1e-5,
        );

        // Inference tensor rejected outside inference_mode, allowed inside.
        let mut inf_t = inference_mode(|| Tensor::from_f32(&[1.0, 2.0], &[1, 2], Device::Cpu))?;
        assert!(matches!(
            inf_t.squeeze_(None),
            Err(FireError::InvalidArgument(_))
        ));
        inference_mode(|| inf_t.squeeze_(None))?;
        assert_eq!(inf_t.dims(), &[2]);
        Ok(())
    }

    #[test]
    fn structural_scan_indexing_and_renorm_inplace() -> FireResult<()> {
        let m = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?;
        m.tril_(0)?;
        assert_close("tril_", &m.to_f32_vec()?, &[1.0, 0.0, 3.0, 4.0], 1e-6);
        m.triu_(0)?;
        assert_close("triu_", &m.to_f32_vec()?, &[1.0, 0.0, 0.0, 4.0], 1e-6);

        let c = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?;
        c.cumsum_(1)?;
        assert_close("cumsum_", &c.to_f32_vec()?, &[1.0, 3.0, 3.0, 7.0], 1e-6);
        c.cumprod_(0)?;
        assert_close("cumprod_", &c.to_f32_vec()?, &[1.0, 3.0, 3.0, 21.0], 1e-6);

        let r = Tensor::from_f32(
            &[1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0],
            &[3, 3],
            Device::Cpu,
        )?;
        r.renorm_(1.0, 0, 5.0)?;
        assert_close(
            "renorm_",
            &r.to_f32_vec()?,
            &[
                1.0,
                1.0,
                1.0,
                5.0 / 3.0,
                5.0 / 3.0,
                5.0 / 3.0,
                5.0 / 3.0,
                5.0 / 3.0,
                5.0 / 3.0,
            ],
            1e-5,
        );

        let n = Tensor::from_f32(
            &[f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 2.0],
            &[4],
            Device::Cpu,
        )?;
        n.nan_to_num_(Some(-1.0), Some(10.0), Some(-10.0))?;
        assert_close(
            "nan_to_num_",
            &n.to_f32_vec()?,
            &[-1.0, 10.0, -10.0, 2.0],
            1e-6,
        );

        let ms = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?;
        let mask = Tensor::from_bool(&[true, false, false, true], &[2, 2], Device::Cpu)?;
        let src = Tensor::from_f32(&[9.0, 8.0], &[2], Device::Cpu)?;
        ms.masked_scatter_(&mask, &src)?;
        assert_close(
            "masked_scatter_",
            &ms.to_f32_vec()?,
            &[9.0, 2.0, 3.0, 8.0],
            1e-6,
        );

        let sr = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[4], Device::Cpu)?;
        let idx = Tensor::from_i32(&[0, 0, 2, 2], &[4], Device::Cpu)?;
        let ssrc = Tensor::from_f32(&[10.0, 20.0, 30.0, 40.0], &[4], Device::Cpu)?;
        sr.scatter_reduce_(0, &idx, &ssrc, "sum", true)?;
        assert_close(
            "scatter_reduce_",
            &sr.to_f32_vec()?,
            &[31.0, 2.0, 73.0, 4.0],
            1e-5,
        );
        assert!(matches!(
            sr.scatter_reduce_(0, &idx, &ssrc, "invalid", true),
            Err(FireError::InvalidArgument(_))
        ));

        let ir = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?;
        let iidx = Tensor::from_i32(&[0, 0], &[2], Device::Cpu)?;
        let isrc = Tensor::from_f32(&[5.0, 6.0, 7.0, 8.0], &[2, 2], Device::Cpu)?;
        ir.index_reduce_(0, &iidx, &isrc, "sum", true)?;
        assert_close(
            "index_reduce_",
            &ir.to_f32_vec()?,
            &[13.0, 16.0, 3.0, 4.0],
            1e-5,
        );
        Ok(())
    }

    #[test]
    fn bitwise_compare_and_logical_inplace() -> FireResult<()> {
        let b = Tensor::from_i32(&[0b1100, 0b1010], &[2], Device::Cpu)?;
        let o = Tensor::from_i32(&[0b1010, 0b1100], &[2], Device::Cpu)?;
        b.bitwise_and_(&o)?;
        assert_eq!(b.to_i32_vec()?, vec![0b1000, 0b1000]);
        b.bitwise_or_scalar_(0b0011)?;
        assert_eq!(b.to_i32_vec()?, vec![0b1011, 0b1011]);
        b.bitwise_xor_scalar_(0b0001)?;
        assert_eq!(b.to_i32_vec()?, vec![0b1010, 0b1010]);
        b.bitwise_left_shift_scalar_(1)?;
        assert_eq!(b.to_i32_vec()?, vec![0b10100, 0b10100]);
        b.bitwise_right_shift_scalar_(2)?;
        assert_eq!(b.to_i32_vec()?, vec![0b101, 0b101]);
        b.bitwise_not_()?;
        assert_eq!(b.to_i32_vec()?, vec![!0b101, !0b101]);

        // Comparisons write 0/1 in self.dtype().
        let f = Tensor::from_f32(&[1.0, 2.0, 3.0], &[3], Device::Cpu)?;
        let g = Tensor::from_f32(&[2.0, 2.0, 1.0], &[3], Device::Cpu)?;
        f.lt_(&g)?;
        assert_eq!(f.dtype(), DType::F32);
        assert_close("lt_", &f.to_f32_vec()?, &[1.0, 0.0, 0.0], 0.0);
        f.eq_scalar_(1.0)?;
        assert_close("eq_scalar_", &f.to_f32_vec()?, &[1.0, 0.0, 0.0], 0.0);

        // Logical ops write 0/1 in self.dtype().
        let l1 = Tensor::from_f32(&[1.0, 0.0, 2.0, 0.0], &[4], Device::Cpu)?;
        let l2 = Tensor::from_f32(&[0.0, 1.0, 3.0, 0.0], &[4], Device::Cpu)?;
        l1.logical_xor_(&l2)?;
        assert_eq!(l1.dtype(), DType::F32);
        assert_close(
            "logical_xor_",
            &l1.to_f32_vec()?,
            &[1.0, 1.0, 0.0, 0.0],
            0.0,
        );
        l1.logical_not_()?;
        assert_close(
            "logical_not_",
            &l1.to_f32_vec()?,
            &[0.0, 0.0, 1.0, 1.0],
            0.0,
        );

        // Broadcast expansion rejected without bumping version.
        let small = Tensor::from_f32(&[1.0], &[1], Device::Cpu)?;
        let big = Tensor::from_f32(&[1.0, 2.0, 3.0], &[3], Device::Cpu)?;
        let sv = small.storage_version();
        assert!(matches!(small.eq_(&big), Err(FireError::ShapeMismatch(_))));
        assert_eq!(small.storage_version(), sv);
        Ok(())
    }

    #[test]
    fn float_special_and_blas_inplace() -> FireResult<()> {
        let a = Tensor::from_f32(&[3.0, 5.0], &[2], Device::Cpu)?;
        let b = Tensor::from_f32(&[4.0, 12.0], &[2], Device::Cpu)?;
        a.hypot_(&b)?;
        assert_close("hypot_", &a.to_f32_vec()?, &[5.0, 13.0], 1e-5);

        let e = Tensor::from_f32(&[-0.5, 0.0, 0.5], &[3], Device::Cpu)?;
        e.erfinv_()?;
        let back = e.erf()?;
        assert_close(
            "erfinv_roundtrip",
            &back.to_f32_vec()?,
            &[-0.5, 0.0, 0.5],
            1e-5,
        );

        let pg = Tensor::from_f32(&[1.0, 2.0], &[2], Device::Cpu)?;
        assert!(matches!(
            pg.polygamma_(-1),
            Err(FireError::InvalidArgument(_))
        ));
        pg.polygamma_(0)?;
        let expected_dg = Tensor::from_f32(&[1.0, 2.0], &[2], Device::Cpu)?;
        expected_dg.digamma_()?;
        assert_close(
            "polygamma_digamma",
            &pg.to_f32_vec()?,
            &expected_dg.to_f32_vec()?,
            1e-5,
        );

        // Self-aliasing addmm_ and shape expansion guard.
        let m = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?;
        m.addmm_(&m, &m, 0.5, 1.0)?;
        // 0.5 * [[1,2],[3,4]] + [[7,10],[15,22]] = [[7.5, 11.0], [16.5, 24.0]]
        assert_close(
            "addmm_self_alias",
            &m.to_f32_vec()?,
            &[7.5, 11.0, 16.5, 24.0],
            1e-5,
        );

        let small_bias = Tensor::from_f32(&[1.0, 2.0], &[1, 2], Device::Cpu)?;
        let sv = small_bias.storage_version();
        assert!(matches!(
            small_bias.addmm_(&m, &m, 1.0, 1.0),
            Err(FireError::ShapeMismatch(_))
        ));
        assert_eq!(small_bias.storage_version(), sv);

        // addmv_, addbmm_, baddbmm_, addr_
        let v = Tensor::from_f32(&[1.0, 2.0], &[2], Device::Cpu)?;
        let mat = Tensor::from_f32(&[1.0, 0.0, 0.0, 2.0], &[2, 2], Device::Cpu)?;
        let vec = Tensor::from_f32(&[3.0, 4.0], &[2], Device::Cpu)?;
        v.addmv_(&mat, &vec, 1.0, 2.0)?;
        assert_close("addmv_", &v.to_f32_vec()?, &[7.0, 18.0], 1e-5);

        let out_addr = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?;
        let v1 = Tensor::from_f32(&[1.0, 2.0], &[2], Device::Cpu)?;
        let v2 = Tensor::from_f32(&[3.0, 4.0], &[2], Device::Cpu)?;
        out_addr.addr_(&v1, &v2, 1.0, 1.0)?;
        assert_close(
            "addr_",
            &out_addr.to_f32_vec()?,
            &[4.0, 6.0, 9.0, 12.0],
            1e-5,
        );

        // Leaf mutation under no_grad succeeds.
        let leaf = Tensor::from_f32(&[1.0, 2.0], &[2], Device::Cpu)?.with_requires_grad(true);
        assert!(matches!(leaf.i0_(), Err(FireError::InvalidArgument(_))));
        no_grad(|| leaf.i0_())?;
        assert!(leaf.to_f32_vec()?[0] > 1.26 && leaf.to_f32_vec()?[0] < 1.27);
        Ok(())
    }

    #[test]
    fn wave13_remediation_guards_view_metadata_overlap_complex_amp_and_minors() -> FireResult<()> {
        // 1. CRITICAL-1: non-leaf requires_grad rejected on value mutators, and requires_grad RHS rejected.
        let leaf =
            Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?.with_requires_grad(true);
        let non_leaf = leaf.mul(&leaf)?;
        assert!(matches!(
            non_leaf.tril_(0),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(non_leaf.i0_(), Err(FireError::InvalidArgument(_))));

        let dst = Tensor::zeros(&[2, 2], DType::F32, Device::Cpu)?;
        let rhs_grad = Tensor::ones(&[2, 2], DType::F32, Device::Cpu)?.with_requires_grad(true);
        let rhs_plain = Tensor::ones(&[2, 2], DType::F32, Device::Cpu)?;
        assert!(matches!(
            dst.atan2_(&rhs_grad),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            dst.addmm_(&rhs_grad, &rhs_plain, 1.0, 1.0),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            dst.addmm_(&rhs_plain, &rhs_grad, 1.0, 1.0),
            Err(FireError::InvalidArgument(_))
        ));
        no_grad(|| dst.addmm_(&rhs_grad, &rhs_plain, 1.0, 1.0))?;
        assert_close(
            "no_grad addmm_ rhs",
            &dst.to_f32_vec()?,
            &[2.0, 2.0, 2.0, 2.0],
            1e-5,
        );

        // 2. MAJOR-2 & MAJOR-3: view mutators preserve is_view, is_inference, requires_grad/grad/id/hooks,
        //    and retains_grad.
        let mut normal = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?;
        assert!(!normal.is_view());
        assert!(!normal.is_inference());
        inference_mode(|| normal.transpose_(0, 1))?;
        assert!(!normal.is_view());
        assert!(!normal.is_inference());
        normal.i0_()?; // still writable outside inference_mode

        let mut leaf_ng =
            Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?.with_requires_grad(true);
        let orig_id = leaf_ng.id();
        leaf_ng.mul(&leaf_ng)?.sum_dims(&[], false)?.backward()?;
        assert!(leaf_ng.grad().is_some());
        no_grad(|| leaf_ng.transpose_(0, 1))?;
        assert_eq!(leaf_ng.id(), orig_id);
        assert!(leaf_ng.requires_grad());
        assert!(leaf_ng.is_leaf());
        assert!(!leaf_ng.is_view());
        assert!(leaf_ng.grad().is_some());

        // retain_grad survives non-leaf view mutator under grad mode.
        let x_rg =
            Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?.with_requires_grad(true);
        let w_rg = Tensor::from_f32(&[2.0, 3.0, 4.0, 5.0], &[2, 2], Device::Cpu)?;
        let mut y_rg = x_rg.mul(&w_rg)?;
        y_rg.retain_grad()?;
        y_rg.transpose_(0, 1)?;
        assert!(y_rg.retains_grad());
        assert!(!y_rg.is_view());
        let mask_rg = Tensor::from_f32(&[10.0, 20.0, 30.0, 40.0], &[2, 2], Device::Cpu)?;
        y_rg.mul(&mask_rg)?.sum_dims(&[], false)?.backward()?;
        let y_grad = y_rg.grad().expect("retained grad on transposed non-leaf");
        assert_eq!(y_grad.dims(), &[2, 2]);
        assert_close(
            "y_rg.grad",
            &y_grad.to_f32_vec()?,
            &[10.0, 20.0, 30.0, 40.0],
            1e-5,
        );

        // 3. MAJOR-4: no_grad view of requires_grad leaf rejected under grad mode across all guards.
        let ng_view = no_grad(|| leaf.narrow(0, 0, 1))?;
        assert!(!ng_view.requires_grad());
        assert!(ng_view.is_view() && ng_view.view_base_is_leaf_req_grad());
        assert!(matches!(
            ng_view.add_scalar_(1.0),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(ng_view.i0_(), Err(FireError::InvalidArgument(_))));
        let mut ng_view_mut = ng_view.clone();
        assert!(matches!(
            ng_view_mut.squeeze_(Some(0)),
            Err(FireError::InvalidArgument(_))
        ));

        // 4. MAJOR-5: overlapping destination rejected in copy_ without bumping version.
        let base_ov = Tensor::from_f32(&[1.0, 2.0, 3.0], &[1, 3], Device::Cpu)?;
        let exp_ov = base_ov.expand(&[2, 3])?;
        let v_ov = base_ov.storage_version();
        let src_ov = Tensor::ones(&[2, 3], DType::F32, Device::Cpu)?;
        assert!(matches!(
            exp_ov.copy_(&src_ov),
            Err(FireError::InvalidArgument(_))
        ));
        assert_eq!(base_ov.storage_version(), v_ov);

        let uf_base = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0], &[5], Device::Cpu)?;
        let uf_ov = uf_base.unfold(0, 3, 1)?;
        let v_uf = uf_base.storage_version();
        assert!(matches!(
            uf_ov.copy_(&Tensor::zeros(&[3, 3], DType::F32, Device::Cpu)?),
            Err(FireError::InvalidArgument(_))
        ));
        assert_eq!(uf_base.storage_version(), v_uf);

        // 5. MAJOR-6: nan_to_num_ on Complex64 & Complex128.
        let c64 = crate::ops::complex_fft::complex(
            &Tensor::from_f32(&[f32::NAN, f32::INFINITY, 1.5], &[3], Device::Cpu)?,
            &Tensor::from_f32(&[f32::NEG_INFINITY, f32::NAN, -2.5], &[3], Device::Cpu)?,
        )?;
        let vc = c64.storage_version();
        c64.nan_to_num_(Some(-1.0), Some(10.0), Some(-10.0))?;
        assert_eq!(c64.storage_version(), vc + 1);
        assert_close(
            "c64 nan_to_num_ re",
            &c64.real()?.to_f32_vec()?,
            &[-1.0, 10.0, 1.5],
            1e-6,
        );
        assert_close(
            "c64 nan_to_num_ im",
            &c64.imag()?.to_f32_vec()?,
            &[-10.0, -1.0, -2.5],
            1e-6,
        );

        // 6. MAJOR-7: complex eq_/lt_/logical_not_ in-place.
        let cmp_c = crate::ops::complex_fft::complex(
            &Tensor::from_f32(&[0.0, 1.0], &[2], Device::Cpu)?,
            &Tensor::from_f32(&[1.0, 1.0], &[2], Device::Cpu)?,
        )?;
        assert!(matches!(
            cmp_c.lt_scalar_(1.0),
            Err(FireError::DTypeMismatch(_))
        ));
        cmp_c.logical_not_()?;
        assert_close(
            "complex logical_not_ re",
            &cmp_c.real()?.to_f32_vec()?,
            &[0.0, 0.0],
            1e-6,
        );
        assert_close(
            "complex logical_not_ im",
            &cmp_c.imag()?.to_f32_vec()?,
            &[0.0, 0.0],
            1e-6,
        );

        // 7. MAJOR-8: BLAS in-place mutators preserve F32 precision inside autocast(BF16).
        let precision_val = 1.000_122_1_f32;
        let a_amp = Tensor::from_f32(&[0.0, 0.0, 0.0, 0.0], &[2, 2], Device::Cpu)?;
        let m1_amp = Tensor::from_f32(
            &[precision_val, 0.0, 0.0, precision_val],
            &[2, 2],
            Device::Cpu,
        )?;
        let m2_amp = Tensor::from_f32(&[1.0, 0.0, 0.0, 1.0], &[2, 2], Device::Cpu)?;
        crate::ops::amp::autocast(DType::BF16, || a_amp.addmm_(&m1_amp, &m2_amp, 0.0, 1.0))??;
        assert!((a_amp.to_f32_vec()?[0] - precision_val).abs() < 1e-6);

        // 8. Minors: bitwise bool scalar check, float fmod_/remainder_ with Bool RHS, cumsum_/cumprod_ Bool reject.
        let b_t = Tensor::from_bool(&[true, false], &[2], Device::Cpu)?;
        assert!(matches!(
            b_t.bitwise_and_scalar_(2),
            Err(FireError::DTypeMismatch(_))
        ));
        assert!(matches!(
            b_t.bitwise_or_scalar_(-1),
            Err(FireError::DTypeMismatch(_))
        ));
        assert!(matches!(
            b_t.bitwise_xor_scalar_(3),
            Err(FireError::DTypeMismatch(_))
        ));
        b_t.bitwise_and_scalar_(1)?;
        assert_eq!(b_t.to_bool_vec()?, vec![true, false]);

        assert!(matches!(b_t.cumsum_(0), Err(FireError::DTypeMismatch(_))));
        assert!(matches!(b_t.cumprod_(0), Err(FireError::DTypeMismatch(_))));

        let flt_fmod = Tensor::from_f32(&[3.5, -2.25], &[2], Device::Cpu)?;
        let bool_rhs = Tensor::from_bool(&[true, true], &[2], Device::Cpu)?;
        flt_fmod.fmod_(&bool_rhs)?;
        assert_close(
            "float fmod_ bool",
            &flt_fmod.to_f32_vec()?,
            &[0.5, -0.25],
            1e-6,
        );
        let flt_rem = Tensor::from_f32(&[3.5, -2.25], &[2], Device::Cpu)?;
        flt_rem.remainder_(&bool_rhs)?;
        assert_close(
            "float remainder_ bool",
            &flt_rem.to_f32_vec()?,
            &[0.5, 0.75],
            1e-6,
        );

        Ok(())
    }
}
