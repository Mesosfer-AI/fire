//! `MaskedTensor` and differentiable `fire.masked` reductions/normalizations (Group 21).
//!
//! Matches `torch.masked.MaskedTensor` and `torch.masked.*` with:
//! - Differentiable `where_cond` sanitization so masked-out `NaN`/`Inf`/`0.0` entries NEVER
//!   contaminate forward values or reverse-mode `.grad`.
//! - Native zero-CPU-fallback execution on `Device::Igpu` (for `F32`/`F16`/`BF16`).

mod ops_reduce;

pub use ops_reduce::{
    masked_amax, masked_amin, masked_argmax, masked_argmin, masked_cumprod, masked_cumsum,
    masked_log_softmax, masked_logsumexp, masked_mean, masked_norm, masked_normalize, masked_prod,
    masked_softmax, masked_softmin, masked_std, masked_sum, masked_var,
};

#[cfg(test)]
mod tests;

use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::autograd::no_grad;
use crate::ops::{validate_float_dtype, validate_same_device, validate_same_dtype};
use crate::tensor::Tensor;

#[inline]
pub(super) fn scalar_fill(val: f64, dtype: DType, device: Device) -> FireResult<Tensor> {
    Tensor::full_with_dtype(&[], val, dtype, device)
}

/// Resolves reduction dimensions (`dims: &[]` means all axes), rejecting duplicates and out-of-range
/// indices, returning sorted unique axes.
pub(super) fn resolve_reduce_axes(
    shape: &Shape,
    dims: &[isize],
    op: &str,
) -> FireResult<Vec<usize>> {
    let rank = shape.rank();
    if dims.is_empty() {
        return Ok((0..rank).collect());
    }
    if rank == 0 {
        if dims.len() == 1 && (dims[0] == 0 || dims[0] == -1) {
            return Ok(Vec::new());
        }
        return Err(FireError::InvalidArgument(format!(
            "{op}: invalid reduction dims {dims:?} for 0-D scalar tensor"
        )));
    }
    let mut seen = vec![false; rank];
    let mut axes = Vec::with_capacity(dims.len());
    for &d in dims {
        let u = shape.resolve_dim(d)?;
        if seen[u] {
            return Err(FireError::InvalidArgument(format!(
                "{op}: duplicate reduction dimension {d} (resolved {u})"
            )));
        }
        seen[u] = true;
        axes.push(u);
    }
    axes.sort_unstable();
    Ok(axes)
}

/// Converts a `Bool` mask into `0.0`/`1.0` floating-point tensor via `where_cond` (native iGPU,
/// zero CPU fallback).
pub(super) fn mask_to_float(mask: &Tensor, dtype: DType) -> FireResult<Tensor> {
    no_grad(|| {
        let one = scalar_fill(1.0, dtype, mask.device())?;
        let zero = scalar_fill(0.0, dtype, mask.device())?;
        Tensor::where_cond(mask, &one, &zero)
    })
}

/// Counts `true` entries in `mask` over `dims` as floating-point `dtype` (zero iGPU fallback).
pub(super) fn mask_count_float(
    mask: &Tensor,
    dims: &[isize],
    keepdim: bool,
    dtype: DType,
) -> FireResult<Tensor> {
    no_grad(|| {
        let mf = mask_to_float(mask, dtype)?;
        if mf.rank() == 0 {
            return Ok(mf);
        }
        mf.sum_dims(dims, keepdim)
    })
}

/// Reduces `mask` with logical OR over `dims` (zero CPU fallback on `Device::Igpu`).
pub(super) fn reduce_mask_any(mask: &Tensor, dims: &[isize], keepdim: bool) -> FireResult<Tensor> {
    let _ = resolve_reduce_axes(mask.shape(), dims, "reduce_mask_any")?;
    no_grad(|| {
        if mask.rank() == 0 {
            return mask.clone_tensor();
        }
        let cnt = mask_count_float(mask, dims, keepdim, DType::F32)?;
        cnt.gt_scalar(0.0)
    })
}

/// Tensor paired with an explicit `DType::Bool` validity mask (`true` = observed, `false` = masked),
/// matching `torch.masked.MaskedTensor`.
#[derive(Debug, Clone)]
pub struct MaskedTensor {
    data: Tensor,
    mask: Tensor,
}

impl MaskedTensor {
    /// Constructs a [`MaskedTensor`] from `data` and boolean `mask`, validating `mask.dtype() ==
    /// DType::Bool`, matching device, and broadcasting `data`/`mask` to their common shape.
    pub fn new(data: Tensor, mask: Tensor) -> FireResult<Self> {
        if mask.dtype() != DType::Bool {
            return Err(FireError::DTypeMismatch(format!(
                "MaskedTensor::new: mask must have dtype Bool, got {}",
                mask.dtype()
            )));
        }
        validate_same_device("MaskedTensor::new", &data, &mask)?;
        let common = Shape::broadcast(data.shape(), mask.shape())?;
        let data_exp = if data.shape() == &common {
            data
        } else {
            data.expand(common.dims())?
        };
        let mask_exp = if mask.shape() == &common {
            mask
        } else {
            mask.expand(common.dims())?
        };
        Ok(Self {
            data: data_exp,
            mask: mask_exp,
        })
    }

    /// Returns the underlying data tensor.
    #[inline]
    pub fn data(&self) -> &Tensor {
        &self.data
    }

    /// Returns the boolean validity mask (`true` = valid, `false` = masked).
    #[inline]
    pub fn mask(&self) -> &Tensor {
        &self.mask
    }

    /// Returns the common shape of `data` and `mask`.
    #[inline]
    pub fn shape(&self) -> &Shape {
        self.data.shape()
    }

    /// Returns the dimension sizes slice.
    #[inline]
    pub fn dims(&self) -> &[usize] {
        self.data.dims()
    }

    /// Returns the data tensor dtype.
    #[inline]
    pub fn dtype(&self) -> DType {
        self.data.dtype()
    }

    /// Returns the device on which `data` and `mask` reside.
    #[inline]
    pub fn device(&self) -> Device {
        self.data.device()
    }

    /// Materializes a dense [`Tensor`] with masked-out (`!mask`) positions replaced by
    /// `fill_value`, preserving autograd on observed positions and zeroing gradients on masked
    /// positions (`NaN`-safe).
    pub fn to_tensor(&self, fill_value: f64) -> FireResult<Tensor> {
        let fill = scalar_fill(fill_value, self.dtype(), self.device())?;
        Tensor::where_cond(&self.mask, &self.data, &fill)
    }

    // Elementwise binary ops (intersecting masks, NaN-safe backward)

    fn binary_masked<F>(
        &self,
        other: &MaskedTensor,
        op: &str,
        lhs_fill: f64,
        rhs_fill: f64,
        f: F,
    ) -> FireResult<Self>
    where
        F: FnOnce(&Tensor, &Tensor) -> FireResult<Tensor>,
    {
        validate_same_device(op, &self.data, &other.data)?;
        validate_same_dtype(op, &self.data, &other.data)?;
        validate_float_dtype(op, &self.data)?;

        let out_mask = no_grad(|| self.mask.logical_and(&other.mask))?;
        let common = out_mask.shape();
        let lhs_exp = if self.shape() == common {
            self.data.clone()
        } else {
            self.data.expand(common.dims())?
        };
        let rhs_exp = if other.shape() == common {
            other.data.clone()
        } else {
            other.data.expand(common.dims())?
        };
        let f_lhs = scalar_fill(lhs_fill, self.dtype(), self.device())?;
        let f_rhs = scalar_fill(rhs_fill, self.dtype(), self.device())?;
        let lhs_safe = Tensor::where_cond(&out_mask, &lhs_exp, &f_lhs)?;
        let rhs_safe = Tensor::where_cond(&out_mask, &rhs_exp, &f_rhs)?;
        let out_data = f(&lhs_safe, &rhs_safe)?;
        Ok(Self {
            data: out_data,
            mask: out_mask,
        })
    }

    /// Elementwise masked addition with intersected masks and `NaN`-safe backward.
    pub fn add(&self, other: &MaskedTensor) -> FireResult<Self> {
        self.binary_masked(other, "MaskedTensor::add", 0.0, 0.0, Tensor::add)
    }

    /// Elementwise masked subtraction with intersected masks and `NaN`-safe backward.
    pub fn sub(&self, other: &MaskedTensor) -> FireResult<Self> {
        self.binary_masked(other, "MaskedTensor::sub", 0.0, 0.0, Tensor::sub)
    }

    /// Elementwise masked multiplication with intersected masks and `NaN`-safe backward.
    pub fn mul(&self, other: &MaskedTensor) -> FireResult<Self> {
        self.binary_masked(other, "MaskedTensor::mul", 0.0, 0.0, Tensor::mul)
    }

    /// Elementwise masked division with intersected masks and `NaN`/zero-safe backward.
    pub fn div(&self, other: &MaskedTensor) -> FireResult<Self> {
        self.binary_masked(other, "MaskedTensor::div", 0.0, 1.0, Tensor::div)
    }

    // Elementwise unary ops (NaN-safe backward)

    fn unary_masked<F>(&self, op: &str, safe_fill: f64, f: F) -> FireResult<Self>
    where
        F: FnOnce(&Tensor) -> FireResult<Tensor>,
    {
        validate_float_dtype(op, &self.data)?;
        let fill = scalar_fill(safe_fill, self.dtype(), self.device())?;
        let safe = Tensor::where_cond(&self.mask, &self.data, &fill)?;
        let out_data = f(&safe)?;
        Ok(Self {
            data: out_data,
            mask: self.mask.clone(),
        })
    }

    /// Elementwise masked negation.
    pub fn neg(&self) -> FireResult<Self> {
        self.unary_masked("MaskedTensor::neg", 0.0, Tensor::neg)
    }

    /// Elementwise masked absolute value.
    pub fn abs(&self) -> FireResult<Self> {
        self.unary_masked("MaskedTensor::abs", 0.0, Tensor::abs)
    }

    /// Elementwise masked exponential `exp(x)`.
    pub fn exp(&self) -> FireResult<Self> {
        self.unary_masked("MaskedTensor::exp", 0.0, Tensor::exp)
    }

    /// Elementwise masked natural logarithm `ln(x)` (fills masked slots with `1.0` before `log`).
    pub fn log(&self) -> FireResult<Self> {
        self.unary_masked("MaskedTensor::log", 1.0, Tensor::log)
    }

    /// Elementwise masked square root `sqrt(x)` (fills masked slots with `1.0` before `sqrt`).
    pub fn sqrt(&self) -> FireResult<Self> {
        self.unary_masked("MaskedTensor::sqrt", 1.0, Tensor::sqrt)
    }

    // MaskedTensor reduction methods (returning MaskedTensor with `mask.any`)

    /// Masked sum over `dims`, returning a [`MaskedTensor`] whose mask is `mask.any(dims, keepdim)`.
    pub fn sum(&self, dims: &[isize], keepdim: bool) -> FireResult<Self> {
        let data = masked_sum(&self.data, dims, keepdim, Some(&self.mask))?;
        let mask = reduce_mask_any(&self.mask, dims, keepdim)?;
        Ok(Self { data, mask })
    }

    /// Masked product over `dims`, returning a [`MaskedTensor`] with reduced `any` mask.
    pub fn prod(&self, dims: &[isize], keepdim: bool) -> FireResult<Self> {
        let data = masked_prod(&self.data, dims, keepdim, Some(&self.mask))?;
        let mask = reduce_mask_any(&self.mask, dims, keepdim)?;
        Ok(Self { data, mask })
    }

    /// Masked mean over `dims`, returning a [`MaskedTensor`] with reduced `any` mask.
    pub fn mean(&self, dims: &[isize], keepdim: bool) -> FireResult<Self> {
        let data = masked_mean(&self.data, dims, keepdim, Some(&self.mask))?;
        let mask = reduce_mask_any(&self.mask, dims, keepdim)?;
        Ok(Self { data, mask })
    }

    /// Masked variance over `dims` with Bessel `correction`, returning a [`MaskedTensor`].
    pub fn var(&self, dims: &[isize], correction: usize, keepdim: bool) -> FireResult<Self> {
        let data = masked_var(&self.data, dims, correction, keepdim, Some(&self.mask))?;
        let mask = reduce_mask_any(&self.mask, dims, keepdim)?;
        Ok(Self { data, mask })
    }

    /// Masked standard deviation over `dims` with Bessel `correction`, returning a [`MaskedTensor`].
    pub fn std(&self, dims: &[isize], correction: usize, keepdim: bool) -> FireResult<Self> {
        let data = masked_std(&self.data, dims, correction, keepdim, Some(&self.mask))?;
        let mask = reduce_mask_any(&self.mask, dims, keepdim)?;
        Ok(Self { data, mask })
    }

    /// Masked maximum over `dims`, returning a [`MaskedTensor`] with reduced `any` mask.
    pub fn amax(&self, dims: &[isize], keepdim: bool) -> FireResult<Self> {
        let data = masked_amax(&self.data, dims, keepdim, Some(&self.mask))?;
        let mask = reduce_mask_any(&self.mask, dims, keepdim)?;
        Ok(Self { data, mask })
    }

    /// Masked minimum over `dims`, returning a [`MaskedTensor`] with reduced `any` mask.
    pub fn amin(&self, dims: &[isize], keepdim: bool) -> FireResult<Self> {
        let data = masked_amin(&self.data, dims, keepdim, Some(&self.mask))?;
        let mask = reduce_mask_any(&self.mask, dims, keepdim)?;
        Ok(Self { data, mask })
    }

    /// Masked `ord`-norm over `dims`, returning a [`MaskedTensor`] with reduced `any` mask.
    pub fn norm(&self, ord: f64, dims: &[isize], keepdim: bool) -> FireResult<Self> {
        let data = masked_norm(&self.data, ord, dims, keepdim, Some(&self.mask))?;
        let mask = reduce_mask_any(&self.mask, dims, keepdim)?;
        Ok(Self { data, mask })
    }

    /// Masked log-sum-exp over `dims`, returning a [`MaskedTensor`] with reduced `any` mask.
    pub fn logsumexp(&self, dims: &[isize], keepdim: bool) -> FireResult<Self> {
        let data = masked_logsumexp(&self.data, dims, keepdim, Some(&self.mask))?;
        let mask = reduce_mask_any(&self.mask, dims, keepdim)?;
        Ok(Self { data, mask })
    }
}

/// Convenience constructor matching `torch.masked.masked_tensor`.
pub fn masked_tensor(data: Tensor, mask: Tensor) -> FireResult<MaskedTensor> {
    MaskedTensor::new(data, mask)
}

/// Convenience constructor matching `torch.masked.as_masked_tensor`.
pub fn as_masked_tensor(data: Tensor, mask: Tensor) -> FireResult<MaskedTensor> {
    MaskedTensor::new(data, mask)
}
