//! Wave 12 version-bumping, leaf-guarded in-place `Tensor` mutation methods.
//!
//! Provides PyTorch-compatible in-place binary, scalar, clamp, unary (all 32 `UnaryOp` variants),
//! fused (`addcmul_`, `addcdiv_`), diagonal (`fill_diagonal_`), advanced indexing (`index_put` and
//! `index_put_`), stochastic fill (`bernoulli_`, `exponential_`, `cauchy_`, `log_normal_`,
//! `geometric_`, `random_`), and `detach_` methods.
//!
//! Every in-place mutation:
//! 1. Rejects read-only external buffers, inference tensors mutated outside `inference_mode()`,
//!    and leaf (or view-of-leaf) tensors with `requires_grad == true` while `is_grad_enabled()`.
//!    Non-leaf `requires_grad` tensors and tensors mutated under `no_grad()` succeed and bump the
//!    shared storage version counter by 1 so `SavedTensor` detects post-forward mutations.
//! 2. Rejects broadcasts that would expand `self.shape()` with `FireError::ShapeMismatch`.
//! 3. Computes updated values under `no_grad` without recording stray autograd nodes, writes back
//!    into both contiguous and strided/offset views (preserving zero CPU fallback on iGPU for
//!    native ops), bumps `storage_version()` exactly once, and returns `FireResult<Self>` for
//!    PyTorch-style method chaining.

mod arith_trig_inplace;
mod round_clamp_bit_inplace;

#[cfg(test)]
mod tests;

use fire_backend::{BinaryOp, UnaryOp};
use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::autograd::{is_grad_enabled, is_inference_mode, no_grad};
use crate::tensor::factories::encode_scalar_i64;
use crate::tensor::{checked_byte_len, Tensor};

/// Checks that `target` and `other` broadcast to exactly `target` (cannot expand in-place).
pub(crate) fn check_inplace_broadcast_shape(
    op: &str,
    target: &Shape,
    other: &Shape,
) -> FireResult<()> {
    let bcast = Shape::broadcast(target, other)?;
    if bcast != *target {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: output with shape {target} doesn't match the broadcast shape {bcast}"
        )));
    }
    Ok(())
}

/// Decodes any integer tensor (`I64`, `U64`, `I32`, `U32`, `I16`, `U16`, `I8`, `U8`) to logical row-major `Vec<i64>`.
fn decode_int_tensor_i64(t: &Tensor, op: &str) -> FireResult<Vec<i64>> {
    let bytes = t.to_bytes()?;
    match t.dtype() {
        DType::I64 => Ok(bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&c| i64::from_le_bytes(c))
            .collect()),
        DType::U64 => Ok(bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&c| u64::from_le_bytes(c) as i64)
            .collect()),
        DType::I32 => Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| i64::from(i32::from_le_bytes(c)))
            .collect()),
        DType::U32 => Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| i64::from(u32::from_le_bytes(c)))
            .collect()),
        DType::I16 => Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| i64::from(i16::from_le_bytes(c)))
            .collect()),
        DType::U16 => Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| i64::from(u16::from_le_bytes(c)))
            .collect()),
        DType::I8 => Ok(bytes.iter().map(|&b| i64::from(b as i8)).collect()),
        DType::U8 => Ok(bytes.iter().map(|&b| i64::from(b)).collect()),
        other => Err(FireError::DTypeMismatch(format!(
            "{op}: expected integer dtype, got {other}"
        ))),
    }
}

/// Encodes `Vec<i64>` values into little-endian bytes for `dtype` and constructs a tensor.
pub(super) fn encode_int_vec_tensor(
    vals: &[i64],
    dims: &[usize],
    dtype: DType,
    device: Device,
) -> FireResult<Tensor> {
    let mut bytes = Vec::with_capacity(checked_byte_len(vals.len(), dtype)?);
    for &v in vals {
        let (pat, w) = encode_scalar_i64(v, dtype);
        bytes.extend_from_slice(&pat[..w]);
    }
    Tensor::from_bytes(&bytes, dims, dtype, device)
}

/// Returns inclusive `(min, max)` bounds in `i64` for integer `DType`s.
pub(super) fn int_dtype_bounds(dtype: DType, op: &str) -> FireResult<(i64, i64)> {
    match dtype {
        DType::U8 => Ok((0, i64::from(u8::MAX))),
        DType::I8 => Ok((i64::from(i8::MIN), i64::from(i8::MAX))),
        DType::U16 => Ok((0, i64::from(u16::MAX))),
        DType::I16 => Ok((i64::from(i16::MIN), i64::from(i16::MAX))),
        DType::U32 => Ok((0, i64::from(u32::MAX))),
        DType::I32 => Ok((i64::from(i32::MIN), i64::from(i32::MAX))),
        DType::U64 => Ok((0, i64::MAX)),
        DType::I64 => Ok((i64::MIN, i64::MAX)),
        other => Err(FireError::DTypeMismatch(format!(
            "{op}: expected integer dtype, got {other}"
        ))),
    }
}

/// Validates that `v` is a finite, integral `f64` representable as `i64` for integer ops.
pub(crate) fn validate_int_scalar_f64(op: &str, v: f64, dtype: DType) -> FireResult<i64> {
    if !v.is_finite() || v.fract() != 0.0 {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: non-integer scalar {v} cannot be applied to integer dtype {dtype}"
        )));
    }
    if !(i64::MIN as f64..9_223_372_036_854_775_808.0).contains(&v) {
        return Err(FireError::InvalidArgument(format!(
            "{op}: integer scalar {v} is out of i64 range for integer dtype {dtype}"
        )));
    }
    Ok(v as i64)
}

impl Tensor {
    /// PyTorch-compatible in-place mutation guard for Wave 12 surface in-place methods:
    /// - Rejects read-only external storage buffers.
    /// - Rejects inference tensors mutated outside `inference_mode()`.
    /// - Rejects leaf tensors (and views of leaf tensors) with `requires_grad == true` when
    ///   gradient tracking is enabled (`is_grad_enabled()`), matching PyTorch.
    /// - Allows non-leaf tensors (`grad_fn().is_some()`) and mutations under `no_grad()`,
    ///   relying on storage version bumping for `SavedTensor` safety.
    pub(crate) fn ensure_surface_inplace_allowed(&self, op: &str) -> FireResult<()> {
        self.ensure_writable()?;
        if self.is_inference() && !is_inference_mode() {
            return Err(FireError::InvalidArgument(format!(
                "{op}: in-place update to inference tensor outside inference_mode is not allowed"
            )));
        }
        if is_grad_enabled() {
            if self.requires_grad() && self.grad_fn().is_none() {
                return Err(FireError::InvalidArgument(format!(
                    "{op}: a leaf Variable that requires grad is being used in an in-place operation"
                )));
            }
            if self.is_view() && self.view_base_is_leaf_req_grad() {
                return Err(FireError::InvalidArgument(format!(
                    "{op}: a view of a leaf Variable that requires grad is being used in an in-place operation"
                )));
            }
        }
        Ok(())
    }

    pub(super) fn ensure_no_internal_overlap(&self) -> FireResult<()> {
        if self.has_internal_overlap() {
            return Err(FireError::InvalidArgument(
                "unsupported operation: more than one element of the written-to tensor refers to a single memory location"
                    .into(),
            ));
        }
        Ok(())
    }

    pub(super) fn cuda_int_binary(
        &self,
        other: &Tensor,
        op: BinaryOp,
        _ord: usize,
    ) -> FireResult<Self> {
        let out_buf = Tensor::with_two_views(self, other, |va, vb| {
            fire_backend::run_int_binary_cuda(op, va, vb, self.shape())
        })?;
        Ok(Tensor::from_storage_buffer(
            out_buf,
            self.shape().clone(),
            self.dtype(),
        ))
    }

    pub(super) fn cuda_int_unary_inplace(&self, op: UnaryOp, _ord: usize) -> FireResult<Self> {
        self.ensure_no_internal_overlap()?;
        if self.numel() == 0 {
            self.storage().bump_version();
            return Ok(self.clone());
        }
        let src = if self.is_dense_packed() {
            self.clone()
        } else {
            no_grad(|| self.contiguous())?
        };
        let out_buf = src.with_view(|vx| fire_backend::run_int_unary_cuda(op, vx))?;
        let out = Tensor::from_storage_buffer(out_buf, self.shape().clone(), self.dtype());
        self.copy_(&out)?;
        Ok(self.clone())
    }

    pub(super) fn cuda_int_scalar_binary_inplace(
        &self,
        scalar: i64,
        op: BinaryOp,
        ord: usize,
    ) -> FireResult<Self> {
        self.ensure_no_internal_overlap()?;
        if self.numel() == 0 {
            self.storage().bump_version();
            return Ok(self.clone());
        }
        let out = if self.rank() <= 8 {
            let scalar_shape: &[usize] = if self.rank() == 0 { &[] } else { &[1] };
            let s_t = Tensor::full_i64(scalar_shape, scalar, self.dtype(), self.device())?;
            no_grad(|| self.cuda_int_binary(&s_t, op, ord))?
        } else {
            let flat = no_grad(|| self.reshape(&[self.numel()]))?;
            let s_t = Tensor::full_i64(&[1], scalar, self.dtype(), self.device())?;
            no_grad(|| flat.cuda_int_binary(&s_t, op, ord)?.reshape(self.dims()))?
        };
        self.copy_(&out)?;
        Ok(self.clone())
    }

    pub(super) fn igpu_int_scalar_add_sub_inplace(
        &self,
        scalar: i64,
        is_sub: bool,
    ) -> FireResult<Self> {
        self.ensure_no_internal_overlap()?;
        if self.numel() == 0 {
            self.storage().bump_version();
            return Ok(self.clone());
        }
        let scalar_shape: &[usize] = if self.rank() == 0 { &[] } else { &[1] };
        let out = no_grad(|| -> FireResult<Tensor> {
            if self.dtype() == DType::I16 {
                let s_t = Tensor::full_i64(scalar_shape, scalar, DType::I16, Device::Igpu)?;
                let op = if is_sub { BinaryOp::Sub } else { BinaryOp::Add };
                let buf = Tensor::with_two_views(self, &s_t, |va, vb| {
                    fire_backend::run_binary(op, va, vb, self.shape())
                })?;
                return Ok(Tensor::from_storage_buffer(
                    buf,
                    self.shape().clone(),
                    DType::I16,
                ));
            }
            // Two's complement: `x.wrapping_add(s) == x.wrapping_sub(s.wrapping_neg())` for all `s`.
            let eff_s = if is_sub {
                scalar
            } else {
                scalar.wrapping_neg()
            };
            let s_t = Tensor::full_i64(scalar_shape, eff_s, self.dtype(), Device::Igpu)?;
            let (sh, buf) = Tensor::with_two_views(self, &s_t, fire_backend::run_int_sub_wrap)?;
            Ok(Tensor::from_storage_buffer(buf, sh, self.dtype()))
        })?;
        self.copy_(&out)?;
        Ok(self.clone())
    }

    pub(super) fn igpu_int_binary_add_sub_inplace(
        &self,
        other: &Tensor,
        is_sub: bool,
    ) -> FireResult<Self> {
        self.ensure_no_internal_overlap()?;
        if self.numel() == 0 {
            self.storage().bump_version();
            return Ok(self.clone());
        }
        let out = no_grad(|| -> FireResult<Tensor> {
            if self.dtype() == DType::I16 {
                let op = if is_sub { BinaryOp::Sub } else { BinaryOp::Add };
                let buf = Tensor::with_two_views(self, other, |va, vb| {
                    fire_backend::run_binary(op, va, vb, self.shape())
                })?;
                return Ok(Tensor::from_storage_buffer(
                    buf,
                    self.shape().clone(),
                    DType::I16,
                ));
            }
            let rhs = if is_sub {
                other.clone()
            } else {
                let z_shape: &[usize] = if other.rank() == 0 { &[] } else { &[1] };
                let zero = Tensor::full_i64(z_shape, 0, other.dtype(), Device::Igpu)?;
                let (sh, neg_buf) =
                    Tensor::with_two_views(&zero, other, fire_backend::run_int_sub_wrap)?;
                Tensor::from_storage_buffer(neg_buf, sh, other.dtype())
            };
            let (sh, buf) = Tensor::with_two_views(self, &rhs, fire_backend::run_int_sub_wrap)?;
            Ok(Tensor::from_storage_buffer(buf, sh, self.dtype()))
        })?;
        self.copy_(&out)?;
        Ok(self.clone())
    }

    pub(super) fn cuda_int_scaled_binary_inplace(
        &self,
        other: &Tensor,
        alpha: i64,
        op: BinaryOp,
        ord: usize,
    ) -> FireResult<Self> {
        self.ensure_no_internal_overlap()?;
        if self.numel() == 0 {
            self.storage().bump_version();
            return Ok(self.clone());
        }
        let out = no_grad(|| -> FireResult<Tensor> {
            let (lhs, rhs_raw, unflatten) = if self.rank() <= 8 {
                (self.clone(), other.clone(), false)
            } else {
                let flat_self = self.reshape(&[self.numel()])?;
                let flat_other = if other.numel() == 1 {
                    other.reshape(&[1])?
                } else {
                    other.reshape(&[self.numel()])?
                };
                (flat_self, flat_other, true)
            };
            let rhs = if alpha == 1 {
                rhs_raw
            } else {
                let scalar_shape: &[usize] = if rhs_raw.rank() == 0 { &[] } else { &[1] };
                let a_t = Tensor::full_i64(scalar_shape, alpha, self.dtype(), self.device())?;
                rhs_raw.cuda_int_binary(&a_t, BinaryOp::Mul, ord)?
            };
            let res = lhs.cuda_int_binary(&rhs, op, ord)?;
            if unflatten {
                res.reshape(self.dims())
            } else {
                Ok(res)
            }
        })?;
        self.copy_(&out)?;
        Ok(self.clone())
    }

    pub(super) fn int_unary_inplace(&self, op: &str, f: impl Fn(i64) -> i64) -> FireResult<Self> {
        self.ensure_no_internal_overlap()?;
        if self.device() == Device::Meta || self.numel() == 0 {
            self.storage().bump_version();
            return Ok(self.clone());
        }
        crate::record_host_fallback(self.device());
        let vals: Vec<i64> = decode_int_tensor_i64(self, op)?
            .into_iter()
            .map(f)
            .collect();
        let out = encode_int_vec_tensor(&vals, self.dims(), self.dtype(), self.device())?;
        self.copy_(&out)?;
        Ok(self.clone())
    }

    pub(super) fn int_binary_inplace(
        &self,
        other: &Tensor,
        op: &str,
        f: impl Fn(i64, i64) -> i64,
    ) -> FireResult<Self> {
        self.ensure_no_internal_overlap()?;
        if self.device() == Device::Meta || self.numel() == 0 {
            self.storage().bump_version();
            return Ok(self.clone());
        }
        crate::record_host_fallback(self.device());
        let expanded = no_grad(|| {
            if other.shape() == self.shape() {
                Ok(other.clone())
            } else {
                other.expand(self.dims())
            }
        })?;
        let lhs = decode_int_tensor_i64(self, op)?;
        let rhs = decode_int_tensor_i64(&expanded, op)?;
        let vals: Vec<i64> = lhs.into_iter().zip(rhs).map(|(a, b)| f(a, b)).collect();
        let out = encode_int_vec_tensor(&vals, self.dims(), self.dtype(), self.device())?;
        self.copy_(&out)?;
        Ok(self.clone())
    }

    pub(super) fn unary_inplace(&self, op: UnaryOp, name: &str) -> FireResult<Self> {
        self.ensure_surface_inplace_allowed(name)?;
        let out = no_grad(|| self.unary_op(op, name))?;
        self.copy_(&out)?;
        Ok(self.clone())
    }
}
