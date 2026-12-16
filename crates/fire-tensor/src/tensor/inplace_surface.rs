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

use fire_backend::{BinaryOp, StorageBuffer, UnaryOp};
use fire_types::{with_default_generator, DType, Device, FireError, FireResult, Generator, Shape};

use crate::autograd::{is_grad_enabled, is_inference_mode, no_grad};
use crate::ops::{
    scalar_const_f64_like, validate_float_dtype, validate_same_device, validate_same_dtype,
};
use crate::tensor::factories::{encode_scalar, encode_scalar_i64};
use crate::tensor::{checked_byte_len, Tensor};

// ============================================================================
// Internal Guards & Helpers
// ============================================================================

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

/// Checks that `(target, t1, t2)` broadcast to exactly `target` (cannot expand in-place).
fn check_inplace_broadcast_shape_2(
    op: &str,
    target: &Shape,
    t1: &Shape,
    t2: &Shape,
) -> FireResult<()> {
    let pair = Shape::broadcast(t1, t2)?;
    let bcast = Shape::broadcast(target, &pair)?;
    if bcast != *target {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: output with shape {target} doesn't match the broadcast shape {bcast}"
        )));
    }
    Ok(())
}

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
fn encode_int_vec_tensor(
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
fn int_dtype_bounds(dtype: DType, op: &str) -> FireResult<(i64, i64)> {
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

    fn ensure_no_internal_overlap(&self) -> FireResult<()> {
        if self.has_internal_overlap() {
            return Err(FireError::InvalidArgument(
                "unsupported operation: more than one element of the written-to tensor refers to a single memory location"
                    .into(),
            ));
        }
        Ok(())
    }

    fn cuda_int_binary(&self, other: &Tensor, op: BinaryOp, ord: usize) -> FireResult<Self> {
        let ctx = fire_backend::cuda::cuda_context_for_ordinal(ord)?;
        let out_buf = Tensor::with_two_views(self, other, |va, vb| {
            ctx.run_binary_broadcast(op, va, vb, self.shape())
        })?;
        Ok(Tensor::from_storage_buffer(
            StorageBuffer::Cuda(out_buf),
            self.shape().clone(),
            self.dtype(),
        ))
    }

    fn cuda_int_unary_inplace(&self, op: UnaryOp, ord: usize) -> FireResult<Self> {
        self.ensure_no_internal_overlap()?;
        if self.numel() == 0 {
            self.storage().bump_version();
            return Ok(self.clone());
        }
        let ctx = fire_backend::cuda::cuda_context_for_ordinal(ord)?;
        let src = if self.is_dense_packed() {
            self.clone()
        } else {
            no_grad(|| self.contiguous())?
        };
        let byte_len = checked_byte_len(src.numel(), src.dtype())?;
        let mut out_buf = ctx.alloc_zeroed(byte_len)?;
        src.storage().with_buffer(|sb| match sb {
            StorageBuffer::Cuda(cb) => {
                ctx.launch_unary(
                    cb,
                    &mut out_buf,
                    src.storage_offset(),
                    src.numel(),
                    op,
                    src.dtype(),
                )?;
                Ok(())
            }
            other => Err(FireError::DeviceMismatch(format!(
                "cuda_int_unary_inplace expected Cuda storage, got {}",
                other.device()
            ))),
        })?;
        let out = Tensor::from_storage_buffer(
            StorageBuffer::Cuda(out_buf),
            self.shape().clone(),
            self.dtype(),
        );
        self.copy_(&out)?;
        Ok(self.clone())
    }

    fn cuda_int_scalar_binary_inplace(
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
        let scalar_shape: &[usize] = if self.rank() == 0 { &[] } else { &[1] };
        let s_t = Tensor::full_i64(scalar_shape, scalar, self.dtype(), self.device())?;
        let out = no_grad(|| self.cuda_int_binary(&s_t, op, ord))?;
        self.copy_(&out)?;
        Ok(self.clone())
    }

    fn cuda_int_scaled_binary_inplace(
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
            let rhs = if alpha == 1 {
                other.clone()
            } else {
                let scalar_shape: &[usize] = if other.rank() == 0 { &[] } else { &[1] };
                let a_t = Tensor::full_i64(scalar_shape, alpha, self.dtype(), self.device())?;
                other.cuda_int_binary(&a_t, BinaryOp::Mul, ord)?
            };
            self.cuda_int_binary(&rhs, op, ord)
        })?;
        self.copy_(&out)?;
        Ok(self.clone())
    }

    fn int_unary_inplace(&self, op: &str, f: impl Fn(i64) -> i64) -> FireResult<Self> {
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

    fn int_binary_inplace(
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

    fn unary_inplace(&self, op: UnaryOp, name: &str) -> FireResult<Self> {
        self.ensure_surface_inplace_allowed(name)?;
        let out = no_grad(|| self.unary_op(op, name))?;
        self.copy_(&out)?;
        Ok(self.clone())
    }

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

    // ========================================================================
    // Binary In-Place (Tensor & Scalar)
    // ========================================================================

    /// In-place scaled addition `self += alpha * other` (matching `torch.Tensor.add_`).
    pub fn add_(&self, other: &Tensor, alpha: f64) -> FireResult<Self> {
        self.ensure_surface_inplace_allowed("add_")?;
        validate_same_device("add_", self, other)?;
        validate_same_dtype("add_", self, other)?;
        check_inplace_broadcast_shape("add_", self.shape(), other.shape())?;

        if self.dtype().is_integer() {
            let a = validate_int_scalar_f64("add_", alpha, self.dtype())?;
            if let Device::Cuda(ord) = self.device() {
                if self.rank() <= 8 {
                    return self.cuda_int_scaled_binary_inplace(other, a, BinaryOp::Add, ord);
                }
            }
            return self
                .int_binary_inplace(other, "add_", |x, y| x.wrapping_add(a.wrapping_mul(y)));
        }

        let out = no_grad(|| -> FireResult<Tensor> {
            if alpha == 1.0 {
                self.add(other)
            } else {
                let alpha_t = scalar_const_f64_like(alpha, other)?;
                let scaled = other.mul(&alpha_t)?;
                self.add(&scaled)
            }
        })?;
        self.copy_(&out)?;
        Ok(self.clone())
    }

    /// In-place scalar addition `self += val` (matching `torch.Tensor.add_(scalar)`).
    pub fn add_scalar_(&self, val: f64) -> FireResult<Self> {
        self.ensure_surface_inplace_allowed("add_")?;
        if self.dtype().is_integer() {
            let s = validate_int_scalar_f64("add_", val, self.dtype())?;
            if let Device::Cuda(ord) = self.device() {
                if self.rank() <= 8 {
                    return self.cuda_int_scalar_binary_inplace(s, BinaryOp::Add, ord);
                }
            }
            return self.int_unary_inplace("add_", |x| x.wrapping_add(s));
        }
        let out = no_grad(|| {
            let s = scalar_const_f64_like(val, self)?;
            self.add(&s)
        })?;
        self.copy_(&out)?;
        Ok(self.clone())
    }

    /// In-place scaled subtraction `self -= alpha * other` (matching `torch.Tensor.sub_`).
    pub fn sub_(&self, other: &Tensor, alpha: f64) -> FireResult<Self> {
        self.ensure_surface_inplace_allowed("sub_")?;
        validate_same_device("sub_", self, other)?;
        validate_same_dtype("sub_", self, other)?;
        check_inplace_broadcast_shape("sub_", self.shape(), other.shape())?;

        // Muon's final parameter update already has a dense FP32 delta. Avoid
        // allocating a second full stack and copying the subtraction back.
        if alpha == 1.0
            && !is_grad_enabled()
            && matches!(self.device(), Device::Cuda(_))
            && self.dtype() == DType::F32
            && self.rank() <= 8
            && self.shape() == other.shape()
            && self.is_contiguous()
            && other.is_contiguous()
            && self.storage_id() != other.storage_id()
        {
            self.add_scaled_(other, -1.0)?;
            return Ok(self.clone());
        }

        if self.dtype().is_integer() {
            let a = validate_int_scalar_f64("sub_", alpha, self.dtype())?;
            if let Device::Cuda(ord) = self.device() {
                if self.rank() <= 8 {
                    return self.cuda_int_scaled_binary_inplace(other, a, BinaryOp::Sub, ord);
                }
            }
            return self
                .int_binary_inplace(other, "sub_", |x, y| x.wrapping_sub(a.wrapping_mul(y)));
        }

        let out = no_grad(|| -> FireResult<Tensor> {
            if alpha == 1.0 {
                self.sub(other)
            } else {
                let alpha_t = scalar_const_f64_like(alpha, other)?;
                let scaled = other.mul(&alpha_t)?;
                self.sub(&scaled)
            }
        })?;
        self.copy_(&out)?;
        Ok(self.clone())
    }

    /// In-place scalar subtraction `self -= val` (matching `torch.Tensor.sub_(scalar)`).
    pub fn sub_scalar_(&self, val: f64) -> FireResult<Self> {
        self.ensure_surface_inplace_allowed("sub_")?;
        if self.dtype().is_integer() {
            let s = validate_int_scalar_f64("sub_", val, self.dtype())?;
            if let Device::Cuda(ord) = self.device() {
                if self.rank() <= 8 {
                    return self.cuda_int_scalar_binary_inplace(s, BinaryOp::Sub, ord);
                }
            }
            return self.int_unary_inplace("sub_", |x| x.wrapping_sub(s));
        }
        let out = no_grad(|| {
            let s = scalar_const_f64_like(val, self)?;
            self.sub(&s)
        })?;
        self.copy_(&out)?;
        Ok(self.clone())
    }

    /// In-place elementwise multiplication `self *= other` (matching `torch.Tensor.mul_`).
    pub fn mul_(&self, other: &Tensor) -> FireResult<Self> {
        self.ensure_surface_inplace_allowed("mul_")?;
        validate_same_device("mul_", self, other)?;
        validate_same_dtype("mul_", self, other)?;
        check_inplace_broadcast_shape("mul_", self.shape(), other.shape())?;

        if self.dtype().is_integer() {
            if let Device::Cuda(ord) = self.device() {
                if self.rank() <= 8 {
                    return self.cuda_int_scaled_binary_inplace(other, 1, BinaryOp::Mul, ord);
                }
            }
            return self.int_binary_inplace(other, "mul_", i64::wrapping_mul);
        }

        let out = no_grad(|| self.mul(other))?;
        self.copy_(&out)?;
        Ok(self.clone())
    }

    /// In-place scalar multiplication `self *= val` (matching `torch.Tensor.mul_(scalar)`).
    pub fn mul_scalar_(&self, val: f64) -> FireResult<Self> {
        self.ensure_surface_inplace_allowed("mul_")?;
        if self.dtype().is_integer() {
            let s = validate_int_scalar_f64("mul_", val, self.dtype())?;
            if let Device::Cuda(ord) = self.device() {
                if self.rank() <= 8 {
                    return self.cuda_int_scalar_binary_inplace(s, BinaryOp::Mul, ord);
                }
            }
            return self.int_unary_inplace("mul_", |x| x.wrapping_mul(s));
        }
        let out = no_grad(|| {
            let s = scalar_const_f64_like(val, self)?;
            self.mul(&s)
        })?;
        self.copy_(&out)?;
        Ok(self.clone())
    }

    /// In-place elementwise division `self /= other` (matching `torch.Tensor.div_`).
    pub fn div_(&self, other: &Tensor) -> FireResult<Self> {
        self.ensure_surface_inplace_allowed("div_")?;
        validate_same_device("div_", self, other)?;
        validate_same_dtype("div_", self, other)?;
        check_inplace_broadcast_shape("div_", self.shape(), other.shape())?;

        let out = no_grad(|| self.div(other))?;
        self.copy_(&out)?;
        Ok(self.clone())
    }

    /// In-place scalar division `self /= val` (matching `torch.Tensor.div_(scalar)`).
    pub fn div_scalar_(&self, val: f64) -> FireResult<Self> {
        self.ensure_surface_inplace_allowed("div_")?;
        let out = no_grad(|| {
            let s = scalar_const_f64_like(val, self)?;
            self.div(&s)
        })?;
        self.copy_(&out)?;
        Ok(self.clone())
    }

    /// In-place elementwise power `self **= other` (matching `torch.Tensor.pow_`).
    pub fn pow_(&self, other: &Tensor) -> FireResult<Self> {
        self.ensure_surface_inplace_allowed("pow_")?;
        validate_same_device("pow_", self, other)?;
        validate_float_dtype("pow_", self)?;
        check_inplace_broadcast_shape("pow_", self.shape(), other.shape())?;

        let out = no_grad(|| -> FireResult<Tensor> {
            let exp_t = if other.dtype() == self.dtype() {
                other.clone()
            } else if other.dtype().is_floating_point() || other.dtype().is_integer() {
                other.to_dtype(self.dtype())?
            } else {
                return Err(FireError::DTypeMismatch(format!(
                    "pow_: unsupported exponent dtype {}",
                    other.dtype()
                )));
            };
            self.pow_tensor(&exp_t)
        })?;
        self.copy_(&out)?;
        Ok(self.clone())
    }

    /// In-place scalar power `self **= exponent` (matching `torch.Tensor.pow_(scalar)`).
    pub fn pow_scalar_(&self, exponent: f64) -> FireResult<Self> {
        self.ensure_surface_inplace_allowed("pow_")?;
        validate_float_dtype("pow_", self)?;
        let out = no_grad(|| self.pow_scalar(exponent))?;
        self.copy_(&out)?;
        Ok(self.clone())
    }

    // ========================================================================
    // Clamp In-Place
    // ========================================================================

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

    // ========================================================================
    // Unary In-Place (All 32 `UnaryOp` Variants)
    // ========================================================================

    /// In-place absolute value `self = |self|`.
    pub fn abs_(&self) -> FireResult<Self> {
        self.ensure_surface_inplace_allowed("abs_")?;
        if self.dtype().is_integer() {
            if let Device::Cuda(ord) = self.device() {
                return self.cuda_int_unary_inplace(UnaryOp::Abs, ord);
            }
            return self.int_unary_inplace("abs_", i64::wrapping_abs);
        }
        let out = no_grad(|| self.unary_op(UnaryOp::Abs, "abs_"))?;
        self.copy_(&out)?;
        Ok(self.clone())
    }

    /// In-place negation `self = -self`.
    pub fn neg_(&self) -> FireResult<Self> {
        self.ensure_surface_inplace_allowed("neg_")?;
        if self.dtype().is_integer() {
            if let Device::Cuda(ord) = self.device() {
                return self.cuda_int_unary_inplace(UnaryOp::Neg, ord);
            }
            return self.int_unary_inplace("neg_", i64::wrapping_neg);
        }
        let out = no_grad(|| self.neg())?;
        self.copy_(&out)?;
        Ok(self.clone())
    }

    /// In-place natural exponential `self = exp(self)`.
    pub fn exp_(&self) -> FireResult<Self> {
        self.unary_inplace(UnaryOp::Exp, "exp_")
    }

    /// In-place natural logarithm `self = ln(self)`.
    pub fn log_(&self) -> FireResult<Self> {
        self.unary_inplace(UnaryOp::Log, "log_")
    }

    /// In-place square root `self = sqrt(self)`.
    pub fn sqrt_(&self) -> FireResult<Self> {
        self.unary_inplace(UnaryOp::Sqrt, "sqrt_")
    }

    /// In-place reciprocal square root `self = 1 / sqrt(self)`.
    pub fn rsqrt_(&self) -> FireResult<Self> {
        self.unary_inplace(UnaryOp::Rsqrt, "rsqrt_")
    }

    /// In-place sine `self = sin(self)`.
    pub fn sin_(&self) -> FireResult<Self> {
        self.unary_inplace(UnaryOp::Sin, "sin_")
    }

    /// In-place cosine `self = cos(self)`.
    pub fn cos_(&self) -> FireResult<Self> {
        self.unary_inplace(UnaryOp::Cos, "cos_")
    }

    /// In-place hyperbolic tangent `self = tanh(self)`.
    pub fn tanh_(&self) -> FireResult<Self> {
        self.unary_inplace(UnaryOp::Tanh, "tanh_")
    }

    /// In-place logistic sigmoid `self = sigmoid(self)`.
    pub fn sigmoid_(&self) -> FireResult<Self> {
        self.unary_inplace(UnaryOp::Sigmoid, "sigmoid_")
    }

    /// In-place ReLU activation `self = max(self, 0)`.
    pub fn relu_(&self) -> FireResult<Self> {
        self.unary_inplace(UnaryOp::Relu, "relu_")
    }

    /// In-place SiLU activation `self = self * sigmoid(self)`.
    pub fn silu_(&self) -> FireResult<Self> {
        self.unary_inplace(UnaryOp::Silu, "silu_")
    }

    /// In-place exact GELU activation `self = 0.5 * self * (1 + erf(self / sqrt(2)))`.
    pub fn gelu_(&self) -> FireResult<Self> {
        self.unary_inplace(UnaryOp::Gelu, "gelu_")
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

    /// In-place reciprocal `self = 1 / self`.
    pub fn reciprocal_(&self) -> FireResult<Self> {
        self.unary_inplace(UnaryOp::Reciprocal, "reciprocal_")
    }

    /// In-place square `self = self * self`.
    pub fn square_(&self) -> FireResult<Self> {
        self.unary_inplace(UnaryOp::Square, "square_")
    }

    /// In-place Gauss error function `self = erf(self)`.
    pub fn erf_(&self) -> FireResult<Self> {
        self.unary_inplace(UnaryOp::Erf, "erf_")
    }

    /// In-place complementary error function `self = erfc(self)`.
    pub fn erfc_(&self) -> FireResult<Self> {
        self.unary_inplace(UnaryOp::Erfc, "erfc_")
    }

    /// In-place `self = exp(self) - 1`.
    pub fn expm1_(&self) -> FireResult<Self> {
        self.unary_inplace(UnaryOp::Expm1, "expm1_")
    }

    /// In-place `self = ln(1 + self)`.
    pub fn log1p_(&self) -> FireResult<Self> {
        self.unary_inplace(UnaryOp::Log1p, "log1p_")
    }

    /// In-place inverse sine `self = asin(self)`.
    pub fn asin_(&self) -> FireResult<Self> {
        self.unary_inplace(UnaryOp::Asin, "asin_")
    }

    /// In-place inverse cosine `self = acos(self)`.
    pub fn acos_(&self) -> FireResult<Self> {
        self.unary_inplace(UnaryOp::Acos, "acos_")
    }

    /// In-place inverse tangent `self = atan(self)`.
    pub fn atan_(&self) -> FireResult<Self> {
        self.unary_inplace(UnaryOp::Atan, "atan_")
    }

    /// In-place hyperbolic sine `self = sinh(self)`.
    pub fn sinh_(&self) -> FireResult<Self> {
        self.unary_inplace(UnaryOp::Sinh, "sinh_")
    }

    /// In-place hyperbolic cosine `self = cosh(self)`.
    pub fn cosh_(&self) -> FireResult<Self> {
        self.unary_inplace(UnaryOp::Cosh, "cosh_")
    }

    /// In-place inverse hyperbolic cosine `self = acosh(self)` (supports real float and complex).
    pub fn acosh_(&self) -> FireResult<Self> {
        self.ensure_surface_inplace_allowed("acosh_")?;
        let out = no_grad(|| self.acosh())?;
        self.copy_(&out)?;
        Ok(self.clone())
    }

    /// In-place inverse hyperbolic sine `self = asinh(self)` (supports real float and complex).
    pub fn asinh_(&self) -> FireResult<Self> {
        self.ensure_surface_inplace_allowed("asinh_")?;
        let out = no_grad(|| self.asinh())?;
        self.copy_(&out)?;
        Ok(self.clone())
    }

    /// In-place inverse hyperbolic tangent `self = atanh(self)` (supports real float and complex).
    pub fn atanh_(&self) -> FireResult<Self> {
        self.ensure_surface_inplace_allowed("atanh_")?;
        let out = no_grad(|| self.atanh())?;
        self.copy_(&out)?;
        Ok(self.clone())
    }

    /// In-place sign `self = sign(self)`.
    pub fn sign_(&self) -> FireResult<Self> {
        self.ensure_surface_inplace_allowed("sign_")?;
        if self.dtype().is_integer() {
            if let Device::Cuda(ord) = self.device() {
                return self.cuda_int_unary_inplace(UnaryOp::Sign, ord);
            }
            return self.int_unary_inplace("sign_", i64::signum);
        }
        let out = no_grad(|| self.unary_op(UnaryOp::Sign, "sign_"))?;
        self.copy_(&out)?;
        Ok(self.clone())
    }

    // ========================================================================
    // Fused Arithmetic In-Place
    // ========================================================================

    /// In-place fused multiply-add `self += value * (tensor1 * tensor2)`
    /// (matching `torch.Tensor.addcmul_`).
    pub fn addcmul_(&self, tensor1: &Tensor, tensor2: &Tensor, value: f64) -> FireResult<Self> {
        self.ensure_surface_inplace_allowed("addcmul_")?;
        validate_same_device("addcmul_", self, tensor1)?;
        validate_same_device("addcmul_", self, tensor2)?;
        validate_same_dtype("addcmul_", self, tensor1)?;
        validate_same_dtype("addcmul_", self, tensor2)?;
        check_inplace_broadcast_shape_2(
            "addcmul_",
            self.shape(),
            tensor1.shape(),
            tensor2.shape(),
        )?;
        if self.dtype().is_integer() {
            let _ = validate_int_scalar_f64("addcmul_", value, self.dtype())?;
        }

        let out = no_grad(|| self.addcmul(tensor1, tensor2, value))?;
        self.copy_(&out)?;
        Ok(self.clone())
    }

    /// In-place fused divide-add `self += value * (tensor1 / tensor2)`
    /// (matching `torch.Tensor.addcdiv_`).
    pub fn addcdiv_(&self, tensor1: &Tensor, tensor2: &Tensor, value: f64) -> FireResult<Self> {
        self.ensure_surface_inplace_allowed("addcdiv_")?;
        validate_same_device("addcdiv_", self, tensor1)?;
        validate_same_device("addcdiv_", self, tensor2)?;
        validate_same_dtype("addcdiv_", self, tensor1)?;
        validate_same_dtype("addcdiv_", self, tensor2)?;
        check_inplace_broadcast_shape_2(
            "addcdiv_",
            self.shape(),
            tensor1.shape(),
            tensor2.shape(),
        )?;

        let out = no_grad(|| self.addcdiv(tensor1, tensor2, value))?;
        self.copy_(&out)?;
        Ok(self.clone())
    }

    // ========================================================================
    // Diagonal & Advanced Indexing
    // ========================================================================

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

    // ========================================================================
    // Stochastic In-Place Fill Methods
    // ========================================================================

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

    // ========================================================================
    // Detach In-Place
    // ========================================================================

    /// Detaches this tensor binding from the autograd graph in place while sharing storage
    /// (matching `torch.Tensor.detach_`).
    pub fn detach_(&mut self) -> &mut Self {
        *self = self.detach();
        self
    }
}

#[cfg(test)]
mod tests {
    use fire_types::{DType, Device, FireError, FireResult, Generator};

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
    fn inplace_binary_scalar_clamp_and_chaining() -> FireResult<()> {
        let x = Tensor::from_f32(&[1.0, -2.0, 3.0, 0.5, 4.0, -1.5], &[2, 3], Device::Cpu)?;
        let y = Tensor::from_f32(&[0.4, -0.6, 0.8], &[1, 3], Device::Cpu)?;
        let v0 = x.storage_version();
        x.add_(&y, 2.5)?;
        assert_eq!(x.storage_version(), v0 + 1);
        assert_close(
            "add_",
            &x.to_f32_vec()?,
            &[2.0, -3.5, 5.0, 1.5, 2.5, 0.5],
            1e-5,
        );

        x.sub_scalar_(0.5)?.mul_scalar_(2.0)?.div_scalar_(2.0)?;
        assert_eq!(x.storage_version(), v0 + 4);
        assert_close(
            "chained_scalar",
            &x.to_f32_vec()?,
            &[1.5, -4.0, 4.5, 1.0, 2.0, 0.0],
            1e-5,
        );

        x.clamp_(Some(-1.0), Some(2.0))?;
        assert_close(
            "clamp_",
            &x.to_f32_vec()?,
            &[1.5, -1.0, 2.0, 1.0, 2.0, 0.0],
            1e-5,
        );
        x.clamp_min_(0.5)?.clamp_max_(1.5)?;
        assert_close(
            "clamp_min_max_",
            &x.to_f32_vec()?,
            &[1.5, 0.5, 1.5, 1.0, 1.5, 0.5],
            1e-5,
        );

        // Broadcast expansion must fail with ShapeMismatch without bumping version.
        let small = Tensor::from_f32(&[1.0, 2.0], &[2, 1], Device::Cpu)?;
        let big = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], Device::Cpu)?;
        let sv = small.storage_version();
        assert!(matches!(
            small.add_(&big, 1.0),
            Err(FireError::ShapeMismatch(_))
        ));
        assert_eq!(small.storage_version(), sv);
        Ok(())
    }

    #[test]
    fn inplace_leaf_non_leaf_no_grad_and_strided_views() -> FireResult<()> {
        let leaf = Tensor::from_f32(&[1.0, -0.5, 2.0], &[3], Device::Cpu)?.with_requires_grad(true);
        assert!(matches!(
            leaf.add_scalar_(1.0),
            Err(FireError::InvalidArgument(_))
        ));

        // Leaf view also rejected while grad is enabled.
        let leaf_view = leaf.narrow(0, 0, 2)?;
        assert!(matches!(
            leaf_view.add_scalar_(1.0),
            Err(FireError::InvalidArgument(_))
        ));

        // Non-leaf mutation succeeds and bumps version by exactly 1.
        let two = Tensor::full(&[1], 2.0, Device::Cpu)?;
        let y = leaf.mul(&two)?;
        let v0 = y.storage_version();
        y.add_scalar_(1.5)?;
        assert_eq!(y.storage_version(), v0 + 1);
        assert_close("non_leaf", &y.to_f32_vec()?, &[3.5, 0.5, 5.5], 1e-5);

        // Leaf mutation under no_grad succeeds and bumps version by 1.
        let lv0 = leaf.storage_version();
        no_grad(|| leaf.add_scalar_(-0.75))?;
        assert_eq!(leaf.storage_version(), lv0 + 1);
        assert_close("no_grad", &leaf.to_f32_vec()?, &[0.25, -1.25, 1.25], 1e-5);

        // Strided view mutation updates base storage cleanly.
        let base = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?;
        let transposed = base.t()?;
        let col_add = Tensor::from_f32(&[10.0, 20.0], &[1, 2], Device::Cpu)?;
        transposed.add_(&col_add, 1.0)?;
        assert_close(
            "strided_base",
            &base.to_f32_vec()?,
            &[11.0, 12.0, 23.0, 24.0],
            1e-5,
        );

        // detach_ mutates binding in place while sharing storage.
        let mut tracked =
            Tensor::from_f32(&[1.0, 2.0], &[2], Device::Cpu)?.with_requires_grad(true);
        let sid = tracked.storage_id();
        tracked.detach_();
        assert!(!tracked.requires_grad());
        assert_eq!(tracked.storage_id(), sid);
        tracked.mul_scalar_(3.0)?;
        assert_close("detached_mul", &tracked.to_f32_vec()?, &[3.0, 6.0], 1e-5);
        Ok(())
    }

    #[test]
    fn inplace_unary_fused_index_put_and_stochastic() -> FireResult<()> {
        // Unary spot checks across smooth, rounding, inverse hyperbolic, and sign.
        let u = Tensor::from_f32(&[-1.5, 0.5, 2.0], &[3], Device::Cpu)?;
        u.abs_()?.square_()?.sqrt_()?.neg_()?.sign_()?;
        assert_close("unary_chain", &u.to_f32_vec()?, &[-1.0, -1.0, -1.0], 1e-5);

        let hyp = Tensor::from_f32(&[0.5, 1.2], &[2], Device::Cpu)?;
        hyp.sinh_()?.asinh_()?;
        assert_close("sinh_asinh", &hyp.to_f32_vec()?, &[0.5, 1.2], 1e-4);

        let hyp2 = Tensor::from_f32(&[1.5, 2.5], &[2], Device::Cpu)?;
        hyp2.acosh_()?.cosh_()?;
        assert_close("acosh_cosh", &hyp2.to_f32_vec()?, &[1.5, 2.5], 1e-4);

        let hyp3 = Tensor::from_f32(&[-0.4, 0.4], &[2], Device::Cpu)?;
        hyp3.atanh_()?.tanh_()?;
        assert_close("atanh_tanh", &hyp3.to_f32_vec()?, &[-0.4, 0.4], 1e-4);

        // Fused addcmul_ / addcdiv_
        let f = Tensor::from_f32(&[1.0, 2.0, -1.0, 0.5], &[2, 2], Device::Cpu)?;
        let t1 = Tensor::from_f32(&[0.4, -1.2, 2.0, 0.8], &[2, 2], Device::Cpu)?;
        let t2 = Tensor::from_f32(&[1.5, -0.5], &[1, 2], Device::Cpu)?;
        f.addcmul_(&t1, &t2, 0.5)?;
        assert_close("addcmul_", &f.to_f32_vec()?, &[1.3, 2.3, 0.5, 0.3], 1e-5);

        let f2 = Tensor::from_f32(&[1.0, -1.0, 0.5, 2.5], &[2, 2], Device::Cpu)?;
        let d1 = Tensor::from_f32(&[1.2, -0.8, 0.6, 1.8], &[2, 2], Device::Cpu)?;
        let d2 = Tensor::from_f32(&[0.8, 1.5], &[1, 2], Device::Cpu)?;
        f2.addcdiv_(&d1, &d2, 2.0)?;
        assert_close(
            "addcdiv_",
            &f2.to_f32_vec()?,
            &[4.0, -1.0 - 2.0 * 0.8 / 1.5, 2.0, 4.9],
            1e-4,
        );

        // index_put / index_put_
        let x = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2], Device::Cpu)?;
        let i0 = Tensor::from_i32(&[0, 0, 2, 1], &[4], Device::Cpu)?;
        let i1 = Tensor::from_i32(&[1, 1, 0, 0], &[4], Device::Cpu)?;
        let vals = Tensor::from_f32(&[0.5, 1.2, -2.0, 3.3], &[4], Device::Cpu)?;
        let oop = x.index_put(&[i0.clone(), i1.clone()], &vals, true)?;
        assert_close(
            "index_put",
            &oop.to_f32_vec()?,
            &[1.0, 3.7, 6.3, 4.0, 3.0, 6.0],
            1e-5,
        );
        x.index_put_(&[i0, i1], &vals, true)?;
        assert_close(
            "index_put_",
            &x.to_f32_vec()?,
            &[1.0, 3.7, 6.3, 4.0, 3.0, 6.0],
            1e-5,
        );

        // Stochastic fills determinism & domain validation
        let mut g1 = Generator::new(42);
        let mut g2 = Generator::new(42);
        let s1 = Tensor::zeros(&[8], DType::F32, Device::Cpu)?;
        let s2 = Tensor::zeros(&[8], DType::F32, Device::Cpu)?;
        s1.bernoulli_(0.4, Some(&mut g1))?;
        s2.bernoulli_(0.4, Some(&mut g2))?;
        assert_eq!(s1.to_f32_vec()?, s2.to_f32_vec()?);
        assert!(s1.to_f32_vec()?.iter().all(|&v| v == 0.0 || v == 1.0));
        assert!(matches!(
            s1.bernoulli_(1.5, Some(&mut g1)),
            Err(FireError::InvalidArgument(_))
        ));

        s1.exponential_(2.0, Some(&mut g1))?;
        assert!(s1.to_f32_vec()?.iter().all(|&v| v.is_finite() && v > 0.0));
        assert!(matches!(
            s1.exponential_(0.0, Some(&mut g1)),
            Err(FireError::InvalidArgument(_))
        ));

        s1.cauchy_(1.0, 0.5, Some(&mut g1))?;
        assert!(s1.to_f32_vec()?.iter().all(|v| v.is_finite()));
        assert!(matches!(
            s1.cauchy_(0.0, -1.0, Some(&mut g1)),
            Err(FireError::InvalidArgument(_))
        ));

        s1.log_normal_(0.0, 0.25, Some(&mut g1))?;
        assert!(s1.to_f32_vec()?.iter().all(|&v| v.is_finite() && v > 0.0));
        assert!(matches!(
            s1.log_normal_(0.0, -0.1, Some(&mut g1)),
            Err(FireError::InvalidArgument(_))
        ));

        s1.geometric_(0.5, Some(&mut g1))?;
        assert!(s1
            .to_f32_vec()?
            .iter()
            .all(|&v| v >= 1.0 && v.fract() == 0.0));
        s1.geometric_(1.0, Some(&mut g1))?;
        assert_close("geom_p1", &s1.to_f32_vec()?, &[1.0; 8], 0.0);
        assert!(matches!(
            s1.geometric_(0.0, Some(&mut g1)),
            Err(FireError::InvalidArgument(_))
        ));

        let ri = Tensor::zeros(&[16], DType::I32, Device::Cpu)?;
        ri.random_(-3, Some(5), Some(&mut g1))?;
        assert!(ri.to_i32_vec()?.iter().all(|&v| (-3..5).contains(&v)));
        assert!(matches!(
            ri.random_(5, Some(5), Some(&mut g1)),
            Err(FireError::InvalidArgument(_))
        ));
        Ok(())
    }

    #[test]
    fn inplace_leaf_view_guard_survives_backward_and_deep_view_chain() -> FireResult<()> {
        let leaf =
            Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?.with_requires_grad(true);

        // View of leaf must still reject in-place mutation after backward(retain_graph=false)
        // releases the view GradNode's saved input edge.
        let view = leaf.narrow(0, 0, 1)?;
        view.sum_dims(&[], false)?.backward()?;
        assert!(matches!(
            view.add_scalar_(1.0),
            Err(FireError::InvalidArgument(_))
        ));

        // View chain of depth 70 (> previous 64-hop limit) must still reject in-place mutation,
        // both before and after backward(retain_graph=false).
        let mut deep = leaf.t()?;
        for _ in 0..69 {
            deep = deep.t()?;
        }
        assert!(matches!(
            deep.add_scalar_(1.0),
            Err(FireError::InvalidArgument(_))
        ));
        deep.sum_dims(&[], false)?.backward()?;
        assert!(matches!(
            deep.add_scalar_(1.0),
            Err(FireError::InvalidArgument(_))
        ));

        // Non-leaf views remain mutable in place.
        let two = Tensor::full(&[1], 2.0, Device::Cpu)?;
        let non_leaf_view = leaf.mul(&two)?.t()?;
        non_leaf_view.add_scalar_(1.0)?;
        assert_close(
            "non_leaf_view",
            &non_leaf_view.to_f32_vec()?,
            &[3.0, 7.0, 5.0, 9.0],
            1e-5,
        );
        Ok(())
    }

    #[test]
    fn inplace_int_clamp_bounds_and_narrow_dtypes() -> FireResult<()> {
        // U8: out-of-range bounds saturate instead of wrapping, and fractional bounds use ceil/floor.
        let u = Tensor::from_bytes(&[0u8, 1, 2, 10, 255], &[5], DType::U8, Device::Cpu)?;
        u.clamp_(Some(1.5), Some(200.5))?;
        assert_eq!(u.to_bytes()?, vec![2u8, 2, 2, 10, 200]);

        let u_hi = Tensor::from_bytes(&[0u8, 10, 255], &[3], DType::U8, Device::Cpu)?;
        u_hi.clamp_min_(300.0)?;
        assert_eq!(u_hi.to_bytes()?, vec![255u8, 255, 255]);

        let u_lo = Tensor::from_bytes(&[0u8, 10, 255], &[3], DType::U8, Device::Cpu)?;
        u_lo.clamp_max_(-10.0)?;
        assert_eq!(u_lo.to_bytes()?, vec![0u8, 0, 0]);

        let u_inf = Tensor::from_bytes(&[0u8, 42, 255], &[3], DType::U8, Device::Cpu)?;
        u_inf.clamp_(Some(f64::NEG_INFINITY), Some(f64::INFINITY))?;
        assert_eq!(u_inf.to_bytes()?, vec![0u8, 42, 255]);
        u_inf.clamp_min_(f64::INFINITY)?;
        assert_eq!(u_inf.to_bytes()?, vec![255u8, 255, 255]);
        u_inf.clamp_max_(f64::NEG_INFINITY)?;
        assert_eq!(u_inf.to_bytes()?, vec![0u8, 0, 0]);

        // I8: negative & positive fractional bounds + out-of-range & ±inf bounds.
        let i8_t = Tensor::from_i8(&[-128, -2, -1, 0, 1, 2, 127], &[7], Device::Cpu)?;
        i8_t.clamp_(Some(-1.5), Some(1.5))?;
        assert_eq!(i8_t.to_i8_vec()?, vec![-1i8, -1, -1, 0, 1, 1, 1]);

        let i8_max = Tensor::from_i8(&[-100, 0, 100], &[3], Device::Cpu)?;
        i8_max.clamp_min_(200.0)?;
        assert_eq!(i8_max.to_i8_vec()?, vec![127i8, 127, 127]);
        i8_max.clamp_max_(-200.0)?;
        assert_eq!(i8_max.to_i8_vec()?, vec![-128i8, -128, -128]);

        let i8_inf = Tensor::from_i8(&[-50, 0, 50], &[3], Device::Cpu)?;
        i8_inf.clamp_(Some(f64::NEG_INFINITY), Some(f64::INFINITY))?;
        assert_eq!(i8_inf.to_i8_vec()?, vec![-50i8, 0, 50]);

        // I32: out-of-range, ±inf, and fractional bounds (1.5, -1.5).
        let i32_t = Tensor::from_i32(&[-10, -2, -1, 0, 1, 2, 10], &[7], Device::Cpu)?;
        i32_t.clamp_min_(-1.5)?;
        assert_eq!(i32_t.to_i32_vec()?, vec![-1, -1, -1, 0, 1, 2, 10]);
        i32_t.clamp_max_(1.5)?;
        assert_eq!(i32_t.to_i32_vec()?, vec![-1, -1, -1, 0, 1, 1, 1]);

        let i32_neg_hi = Tensor::from_i32(&[-3, -2, -1, 0], &[4], Device::Cpu)?;
        i32_neg_hi.clamp_max_(-1.5)?;
        assert_eq!(i32_neg_hi.to_i32_vec()?, vec![-3, -2, -2, -2]);

        let i32_oor = Tensor::from_i32(&[-5, 0, 5], &[3], Device::Cpu)?;
        i32_oor.clamp_min_(3_000_000_000.0)?;
        assert_eq!(i32_oor.to_i32_vec()?, vec![i32::MAX, i32::MAX, i32::MAX]);
        i32_oor.clamp_max_(-3_000_000_000.0)?;
        assert_eq!(i32_oor.to_i32_vec()?, vec![i32::MIN, i32::MIN, i32::MIN]);
        i32_oor.clamp_(Some(f64::NEG_INFINITY), Some(f64::INFINITY))?;
        assert_eq!(i32_oor.to_i32_vec()?, vec![i32::MIN, i32::MIN, i32::MIN]);
        Ok(())
    }

    #[test]
    fn inplace_int_geometric_clamps_narrow_dtype() -> FireResult<()> {
        let mut rng = Generator::new(12345);
        let t = Tensor::zeros(&[256], DType::I8, Device::Cpu)?;
        t.geometric_(0.01, Some(&mut rng))?;
        let vals = t.to_i8_vec()?;
        assert!(
            vals.iter().all(|&v| v >= 1),
            "geometric_(0.01) on I8 must saturate at i8::MAX instead of wrapping negative: {vals:?}"
        );
        Ok(())
    }

    #[test]
    fn inplace_int_addcmul_and_scalar_range_validation() -> FireResult<()> {
        let x = Tensor::from_i32(&[1, 2, 3, 4], &[2, 2], Device::Cpu)?;
        let t1 = Tensor::from_i32(&[2, -3, 4, 5], &[2, 2], Device::Cpu)?;
        let t2 = Tensor::from_i32(&[3, 2], &[1, 2], Device::Cpu)?;
        let v0 = x.storage_version();
        x.addcmul_(&t1, &t2, 2.0)?;
        assert_eq!(x.storage_version(), v0 + 1);
        assert_eq!(x.to_i32_vec()?, vec![13, -10, 27, 24]);

        // Non-integer and out-of-range finite scalars rejected cleanly.
        assert!(matches!(
            x.addcmul_(&t1, &t2, 0.5),
            Err(FireError::DTypeMismatch(_))
        ));
        assert!(matches!(
            x.addcmul_(&t1, &t2, 1e30),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            x.add_(&t1, 1e30),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            x.add_scalar_(1e30),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            x.sub_(&t1, -1e30),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            x.sub_scalar_(9_223_372_036_854_775_808.0),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            x.mul_scalar_(1e30),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            x.add_scalar_(1.5),
            Err(FireError::DTypeMismatch(_))
        ));
        Ok(())
    }

    #[test]
    fn inplace_complex_inverse_hyperbolic() -> FireResult<()> {
        let re = Tensor::from_f32(&[0.5, 0.0], &[2], Device::Cpu)?;
        let im = Tensor::from_f32(&[0.75, 0.5], &[2], Device::Cpu)?;
        let z = crate::ops::complex_fft::complex(&re, &im)?;
        let expected = z.asinh()?;
        let v0 = z.storage_version();
        z.asinh_()?;
        assert_eq!(z.storage_version(), v0 + 1);
        assert_close(
            "complex_asinh_real",
            &z.real()?.to_f32_vec()?,
            &expected.real()?.to_f32_vec()?,
            1e-5,
        );
        assert_close(
            "complex_asinh_imag",
            &z.imag()?.to_f32_vec()?,
            &expected.imag()?.to_f32_vec()?,
            1e-5,
        );
        // Analytical check: asinh(0 + 0.5i) = 0 + (pi/6)i.
        assert_close(
            "complex_asinh_analytical",
            &[z.real()?.to_f32_vec()?[1], z.imag()?.to_f32_vec()?[1]],
            &[0.0, std::f32::consts::FRAC_PI_6],
            1e-5,
        );

        let z2 = crate::ops::complex_fft::complex(
            &Tensor::from_f32(&[1.5, 0.2], &[2], Device::Cpu)?,
            &Tensor::from_f32(&[0.5, 0.3], &[2], Device::Cpu)?,
        )?;
        let exp_acosh = z2.acosh()?;
        z2.acosh_()?;
        assert_close(
            "complex_acosh_real",
            &z2.real()?.to_f32_vec()?,
            &exp_acosh.real()?.to_f32_vec()?,
            1e-5,
        );
        assert_close(
            "complex_acosh_imag",
            &z2.imag()?.to_f32_vec()?,
            &exp_acosh.imag()?.to_f32_vec()?,
            1e-5,
        );

        let z3 = crate::ops::complex_fft::complex(
            &Tensor::from_f32(&[0.2, -0.3], &[2], Device::Cpu)?,
            &Tensor::from_f32(&[0.4, 0.1], &[2], Device::Cpu)?,
        )?;
        let exp_atanh = z3.atanh()?;
        z3.atanh_()?;
        assert_close(
            "complex_atanh_real",
            &z3.real()?.to_f32_vec()?,
            &exp_atanh.real()?.to_f32_vec()?,
            1e-5,
        );
        assert_close(
            "complex_atanh_imag",
            &z3.imag()?.to_f32_vec()?,
            &exp_atanh.imag()?.to_f32_vec()?,
            1e-5,
        );
        Ok(())
    }

    #[test]
    fn inplace_complex_view_guards_and_inference_metadata() -> FireResult<()> {
        // 1. Complex64 leaf (requires_grad=true): view_as_real tracks leaf-view metadata
        //    and rejects in-place mutation while grad is enabled.
        let z = Tensor::from_c64(&[(1.0, 2.0), (-0.5, 0.25)], &[2], Device::Cpu)?
            .with_requires_grad(true);
        let z_real = z.view_as_real()?;
        assert!(z_real.is_view());
        assert!(z_real.requires_grad());
        let z_ver = z.storage_version();
        assert!(matches!(
            z_real.add_scalar_(1.0),
            Err(FireError::InvalidArgument(_))
        ));
        assert_eq!(z.storage_version(), z_ver);

        // Non-leaf Complex64 control: view_as_real succeeds in-place.
        let z_non_leaf = z.conj()?;
        let z_nl_real = z_non_leaf.view_as_real()?;
        assert!(z_nl_real.is_view());
        assert!(z_nl_real.requires_grad());
        let nl_ver = z_non_leaf.storage_version();
        z_nl_real.add_scalar_(1.0)?;
        assert_eq!(z_non_leaf.storage_version(), nl_ver + 1);
        assert_close(
            "non_leaf_view_as_real",
            &z_nl_real.to_f32_vec()?,
            &[2.0, -1.0, 0.5, 0.75],
            1e-5,
        );

        // no_grad control on leaf view_as_real succeeds and bumps storage version.
        no_grad(|| z_real.add_scalar_(1.0))?;
        assert_eq!(z.storage_version(), z_ver + 1);
        assert_close(
            "no_grad_view_as_real",
            &z_real.to_f32_vec()?,
            &[2.0, 3.0, 0.5, 1.25],
            1e-5,
        );

        // 2. Contiguous [2, 2] F32 leaf (requires_grad=true): view_as_complex tracks leaf-view
        //    metadata and rejects in-place mutation while grad is enabled.
        let x = Tensor::from_f32(&[0.5, 0.75, 0.0, 0.5], &[2, 2], Device::Cpu)?
            .with_requires_grad(true);
        let x_cplx = x.view_as_complex()?;
        assert!(x_cplx.is_view());
        assert!(x_cplx.requires_grad());
        let x_ver = x.storage_version();
        assert!(matches!(
            x_cplx.asinh_(),
            Err(FireError::InvalidArgument(_))
        ));
        assert_eq!(x.storage_version(), x_ver);

        // Non-leaf F32 control: view_as_complex succeeds in-place.
        let two = Tensor::full(&[1], 2.0, Device::Cpu)?;
        let x_non_leaf = x.mul(&two)?;
        let x_nl_cplx = x_non_leaf.view_as_complex()?;
        assert!(x_nl_cplx.is_view());
        assert!(x_nl_cplx.requires_grad());
        let x_nl_ver = x_non_leaf.storage_version();
        x_nl_cplx.asinh_()?;
        assert_eq!(x_non_leaf.storage_version(), x_nl_ver + 1);

        // Non-zero-copy materialized view_as_complex is not a view of the leaf.
        let x_mat_cplx = x.t()?.view_as_complex()?;
        assert!(!x_mat_cplx.is_view());
        assert_ne!(x_mat_cplx.storage_id(), x.storage_id());
        assert!(x_mat_cplx.requires_grad());
        x_mat_cplx.asinh_()?;
        assert_eq!(x.storage_version(), x_ver);

        // Transposed [2, 1] -> [1, 2] has `is_dense_packed() == true` with odd stride 1:
        // `!zero_copy_ok` must allocate fresh storage rather than aliasing leaf or inference storage.
        let x_2x1 = Tensor::from_f32(&[0.5, 0.75], &[2, 1], Device::Cpu)?.with_requires_grad(true);
        let x_2x1_ver = x_2x1.storage_version();
        let c_2x1 = x_2x1.t()?.view_as_complex()?;
        assert!(!c_2x1.is_view());
        assert_ne!(c_2x1.storage_id(), x_2x1.storage_id());
        assert_eq!(c_2x1.strides().as_slice(), &[1]);
        c_2x1.asinh_()?;
        assert_eq!(x_2x1.storage_version(), x_2x1_ver);

        let x_2x1_inf = inference_mode(|| Tensor::from_f32(&[0.5, 0.75], &[2, 1], Device::Cpu))?;
        let x_2x1_inf_ver = x_2x1_inf.storage_version();
        let c_2x1_inf = x_2x1_inf.t()?.view_as_complex()?;
        assert_ne!(c_2x1_inf.storage_id(), x_2x1_inf.storage_id());
        c_2x1_inf.asinh_()?;
        assert_eq!(x_2x1_inf.storage_version(), x_2x1_inf_ver);

        // no_grad control on leaf view_as_complex succeeds and bumps storage version.
        no_grad(|| x_cplx.asinh_())?;
        assert_eq!(x.storage_version(), x_ver + 1);

        // 3. Inference-mode Complex64 tensor preserves is_inference across view_as_real
        //    (both viewing an inference tensor outside inference_mode and viewing inside).
        let z_inf = inference_mode(|| Tensor::from_c64(&[(1.0, -1.0)], &[1], Device::Cpu))?;
        assert!(z_inf.is_inference());
        let z_inf_real = z_inf.view_as_real()?;
        assert!(z_inf_real.is_view());
        assert!(z_inf_real.is_inference());
        assert!(matches!(
            z_inf_real.add_scalar_(1.0),
            Err(FireError::InvalidArgument(_))
        ));

        let z_plain = Tensor::from_c64(&[(2.0, 3.0)], &[1], Device::Cpu)?;
        let z_plain_inf_real = inference_mode(|| z_plain.view_as_real())?;
        assert!(z_plain_inf_real.is_view());
        assert!(z_plain_inf_real.is_inference());
        assert!(matches!(
            z_plain_inf_real.add_scalar_(1.0),
            Err(FireError::InvalidArgument(_))
        ));
        Ok(())
    }

    #[test]
    fn inplace_meta_overlap_rejected_without_version_bump() -> FireResult<()> {
        // Expanded Meta float tensor: bernoulli_, geometric_, random_ reject without bumping version.
        let base_f = Tensor::zeros(&[1, 4], DType::F32, Device::Meta)?;
        let exp_f = base_f.expand(&[3, 4])?;
        assert!(exp_f.has_internal_overlap());
        let vf0 = exp_f.storage_version();
        assert!(matches!(
            exp_f.bernoulli_(0.5, None),
            Err(FireError::InvalidArgument(_))
        ));
        assert_eq!(exp_f.storage_version(), vf0);
        assert!(matches!(
            exp_f.geometric_(0.5, None),
            Err(FireError::InvalidArgument(_))
        ));
        assert_eq!(exp_f.storage_version(), vf0);
        assert!(matches!(
            exp_f.random_(0, Some(10), None),
            Err(FireError::InvalidArgument(_))
        ));
        assert_eq!(exp_f.storage_version(), vf0);

        // Expanded Meta integer tensor: int_unary_inplace (add_scalar_) and int_binary_inplace
        // (add_) reject without bumping version.
        let base_i = Tensor::zeros(&[1, 4], DType::I64, Device::Meta)?;
        let exp_i = base_i.expand(&[3, 4])?;
        let rhs_i = Tensor::zeros(&[3, 4], DType::I64, Device::Meta)?;
        let vi0 = exp_i.storage_version();
        assert!(matches!(
            exp_i.add_scalar_(1.0),
            Err(FireError::InvalidArgument(_))
        ));
        assert_eq!(exp_i.storage_version(), vi0);
        assert!(matches!(
            exp_i.add_(&rhs_i, 1.0),
            Err(FireError::InvalidArgument(_))
        ));
        assert_eq!(exp_i.storage_version(), vi0);

        // Non-overlapping transposed Meta tensors still succeed and bump version.
        let non_ov_f = Tensor::zeros(&[4, 3], DType::F32, Device::Meta)?.t()?;
        let nvf0 = non_ov_f.storage_version();
        non_ov_f.bernoulli_(0.5, None)?;
        non_ov_f.geometric_(0.5, None)?;
        non_ov_f.random_(0, Some(10), None)?;
        assert_eq!(non_ov_f.storage_version(), nvf0 + 3);

        let non_ov_i = Tensor::zeros(&[4, 3], DType::I64, Device::Meta)?.t()?;
        let nvi0 = non_ov_i.storage_version();
        non_ov_i.add_scalar_(1.0)?;
        non_ov_i.add_(&rhs_i, 1.0)?;
        assert_eq!(non_ov_i.storage_version(), nvi0 + 2);
        Ok(())
    }
}
