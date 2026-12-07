//! Wave 11 Group 23 Tensor factories, RNG state accessors, matrix-index helpers, and predicates.
//!
//! Provides both `impl Tensor` methods and matching free functions for:
//! - Global RNG state tensors: [`get_rng_state`], [`set_rng_state`]
//! - Factories & matrix-index helpers: [`eye`], [`randperm`], [`rand_like`], [`randn_like`],
//!   [`randint_like`], [`logspace`], [`tril_indices`], [`triu_indices`], [`diag_embed`],
//!   [`diagflat`], [`unravel_index`]
//! - Predicates & comparisons: [`isfinite`], [`isposinf`], [`isneginf`], [`signbit`], [`sgn`],
//!   [`logical_xor`], [`isclose`], [`allclose`], [`tensor_equal`]

use std::sync::Arc;

use fire_backend::{run_dropin_pred, run_isclose, run_logical_xor, DropinPredOp, StorageBuffer};
use fire_types::{DType, Device, FireError, FireResult, Generator, Shape};

use crate::autograd::{is_grad_enabled, no_grad, GradNode, SavedSlot};
use crate::ops::compare::{decode_bytes_to_f64, decode_bytes_to_i128, decode_bytes_to_i64};
use crate::ops::complex_fft::{complex, complex_abs, complex_sub, imag, real};
use crate::ops::{validate_same_device, validate_same_dtype};
use crate::tensor::factories::{encode_scalar, encode_scalar_i64};
use crate::tensor::{checked_byte_len, Tensor};

// ============================================================================
// Internal Helpers
// ============================================================================

fn with_opt_generator<R>(
    generator: Option<&mut Generator>,
    f: impl FnOnce(&mut Generator) -> FireResult<R>,
) -> FireResult<R> {
    match generator {
        Some(rng) => f(rng),
        None => fire_types::with_default_generator(f),
    }
}

#[inline]
fn next_uniform_f64(rng: &mut Generator) -> f64 {
    ((rng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

#[inline]
fn next_normal_f64(rng: &mut Generator) -> f64 {
    let u1 = next_uniform_f64(rng).clamp(1e-15, 1.0 - 1e-15);
    let u2 = next_uniform_f64(rng);
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

/// Unbiased uniform `usize` in `0..bound` (caller guarantees `bound >= 1`).
#[inline]
fn uniform_usize_below(rng: &mut Generator, bound: u64) -> usize {
    if bound <= 1 {
        return 0;
    }
    let threshold = bound.wrapping_neg() % bound;
    loop {
        let r = rng.next_u64();
        if r >= threshold {
            return (r % bound) as usize;
        }
    }
}

fn shuffle_fisher_yates(perm: &mut [usize], rng: &mut Generator) {
    for i in (1..perm.len()).rev() {
        let j = uniform_usize_below(rng, (i + 1) as u64);
        perm.swap(i, j);
    }
}

fn validate_randperm_dtype(n: usize, dtype: DType) -> FireResult<()> {
    if !dtype.is_integer() && !dtype.is_floating_point() {
        return Err(FireError::DTypeMismatch(format!(
            "randperm() requires integer or floating-point dtype, got {dtype}"
        )));
    }
    if n > 0 {
        let max_val = n - 1;
        let limit: Option<usize> = match dtype {
            DType::I8 => Some(i8::MAX as usize),
            DType::U8 => Some(u8::MAX as usize),
            DType::I16 => Some(i16::MAX as usize),
            DType::U16 => Some(u16::MAX as usize),
            DType::I32 => Some(i32::MAX as usize),
            DType::U32 => usize::try_from(u32::MAX).ok(),
            DType::I64 => usize::try_from(i64::MAX).ok(),
            DType::U64 => usize::try_from(u64::MAX).ok(),
            _ => None,
        };
        if let Some(lim) = limit {
            if max_val > lim {
                return Err(FireError::InvalidArgument(format!(
                    "randperm(): n={n} exceeds representable range for {dtype} (max value {lim})"
                )));
            }
        }
    }
    Ok(())
}

fn sample_float_like(
    input: &Tensor,
    dtype: Option<DType>,
    device: Option<Device>,
    generator: Option<&mut Generator>,
    normal: bool,
) -> FireResult<Tensor> {
    let op = if normal { "randn_like" } else { "rand_like" };
    let target_dtype = dtype.unwrap_or(input.dtype());
    let target_device = device.unwrap_or(input.device());
    if !target_dtype.is_floating_point() && !target_dtype.is_complex() {
        return Err(FireError::DTypeMismatch(format!(
            "{op}() requires floating-point or complex dtype, got {target_dtype}"
        )));
    }
    let shape = Shape::try_new(input.dims())?;
    let numel = shape.numel();
    let byte_len = checked_byte_len(numel, target_dtype)?;
    if target_device == Device::Meta {
        let buf = StorageBuffer::alloc_zeroed(Device::Meta, byte_len)?;
        return Ok(Tensor::from_storage_buffer(buf, shape, target_dtype));
    }
    if target_dtype == DType::F32 {
        return with_opt_generator(generator, |rng| {
            if normal {
                Tensor::randn_with_gen(input.dims(), rng, target_device)
            } else {
                Tensor::rand_with_gen(input.dims(), rng, target_device)
            }
        });
    }
    let bytes = with_opt_generator(generator, |rng| {
        let mut buf = Vec::with_capacity(byte_len);
        match target_dtype {
            DType::F64 => {
                for _ in 0..numel {
                    let v = if normal {
                        next_normal_f64(rng)
                    } else {
                        next_uniform_f64(rng)
                    };
                    buf.extend_from_slice(&v.to_le_bytes());
                }
            }
            DType::Complex64 => {
                for _ in 0..numel {
                    let (re, im) = if normal {
                        (
                            rng.next_normal_f32() * std::f32::consts::FRAC_1_SQRT_2,
                            rng.next_normal_f32() * std::f32::consts::FRAC_1_SQRT_2,
                        )
                    } else {
                        (
                            rng.next_uniform_f32(0.0, 1.0),
                            rng.next_uniform_f32(0.0, 1.0),
                        )
                    };
                    buf.extend_from_slice(&re.to_le_bytes());
                    buf.extend_from_slice(&im.to_le_bytes());
                }
            }
            DType::Complex128 => {
                for _ in 0..numel {
                    let (re, im) = if normal {
                        (
                            next_normal_f64(rng) * std::f64::consts::FRAC_1_SQRT_2,
                            next_normal_f64(rng) * std::f64::consts::FRAC_1_SQRT_2,
                        )
                    } else {
                        (next_uniform_f64(rng), next_uniform_f64(rng))
                    };
                    buf.extend_from_slice(&re.to_le_bytes());
                    buf.extend_from_slice(&im.to_le_bytes());
                }
            }
            _ => {
                for _ in 0..numel {
                    let v = if normal {
                        f64::from(rng.next_normal_f32())
                    } else {
                        f64::from(rng.next_uniform_f32(0.0, 1.0))
                    };
                    let (pat, width) = encode_scalar(v, target_dtype);
                    buf.extend_from_slice(&pat[..width]);
                }
            }
        }
        Ok(buf)
    })?;
    let storage = StorageBuffer::from_bytes(target_device, &bytes)?;
    Ok(Tensor::from_storage_buffer(storage, shape, target_dtype))
}

fn tril_count_checked(row: usize, col: usize, offset: i128, op: &str) -> FireResult<i128> {
    if row == 0 || col == 0 {
        return Ok(0);
    }
    let r_len = row as i128;
    let c_len = col as i128;
    // Row r contributes clamp(r + offset + 1, 0, c_len).
    let r0 = (-offset).clamp(0, r_len);
    let r1 = (c_len - 1 - offset).clamp(r0, r_len);
    let mid_rows = r1 - r0;
    let mid_sum = if mid_rows == 0 {
        0i128
    } else {
        // Sum for r in r0..r1 of (r + offset + 1):
        // first = r0 + offset + 1, last = r1 + offset, term = first + last = r0 + r1 + 2*offset + 1.
        // Exactly one of `mid_rows` and `term` is even.
        let term = r0 + r1 + 2 * offset + 1;
        if (mid_rows & 1) == 0 {
            (mid_rows / 2).checked_mul(term)
        } else {
            mid_rows.checked_mul(term / 2)
        }
        .ok_or_else(|| FireError::InvalidArgument(format!("{op}(): element count overflow")))?
    };
    let full_sum = (r_len - r1)
        .checked_mul(c_len)
        .ok_or_else(|| FireError::InvalidArgument(format!("{op}(): element count overflow")))?;
    mid_sum
        .checked_add(full_sum)
        .ok_or_else(|| FireError::InvalidArgument(format!("{op}(): element count overflow")))
}

fn tri_indices_impl(
    row: usize,
    col: usize,
    offset: isize,
    dtype: DType,
    device: Device,
    is_upper: bool,
) -> FireResult<Tensor> {
    let op = if is_upper {
        "triu_indices"
    } else {
        "tril_indices"
    };
    if !dtype.is_integer() {
        return Err(FireError::DTypeMismatch(format!(
            "{op}() requires integer dtype, got {dtype}"
        )));
    }
    let off = offset as i128;
    let count_i128 = if is_upper {
        if row == 0 || col == 0 {
            0i128
        } else {
            let total = (row as i128).checked_mul(col as i128).ok_or_else(|| {
                FireError::InvalidArgument(format!("{op}(): element count overflow"))
            })?;
            let below = tril_count_checked(row, col, off - 1, op)?;
            total - below
        }
    } else {
        tril_count_checked(row, col, off, op)?
    };
    let k = usize::try_from(count_i128)
        .map_err(|_| FireError::InvalidArgument(format!("{op}(): element count overflow")))?;
    let shape = Shape::try_new(&[2, k])?;
    let byte_len = checked_byte_len(shape.numel(), dtype)?;
    if device == Device::Meta {
        let buf = StorageBuffer::alloc_zeroed(Device::Meta, byte_len)?;
        return Ok(Tensor::from_storage_buffer(buf, shape, dtype));
    }
    if k == 0 {
        let buf = StorageBuffer::alloc_zeroed(device, 0)?;
        return Ok(Tensor::from_storage_buffer(buf, shape, dtype));
    }

    let width = dtype.byte_size();
    let row_section_bytes = checked_byte_len(k, dtype)?;
    let mut bytes = vec![0u8; byte_len];
    let col_i = col as i128;
    let mut idx = 0usize;

    for r in 0..row {
        let (c_start, c_end) = if is_upper {
            let start = (r as i128 + off).clamp(0, col_i) as usize;
            (start, col)
        } else {
            let end = (r as i128 + off + 1).clamp(0, col_i) as usize;
            (0, end)
        };
        if c_start < c_end {
            let (r_pat, _) = encode_scalar_i64(r as i64, dtype);
            for c in c_start..c_end {
                let (c_pat, _) = encode_scalar_i64(c as i64, dtype);
                let r_off = idx * width;
                let c_off = row_section_bytes + r_off;
                bytes[r_off..r_off + width].copy_from_slice(&r_pat[..width]);
                bytes[c_off..c_off + width].copy_from_slice(&c_pat[..width]);
                idx += 1;
            }
        }
    }
    if idx != k {
        return Err(FireError::BackendError(format!(
            "{op}(): internal index count mismatch ({idx} vs {k})"
        )));
    }
    let buf = StorageBuffer::from_bytes(device, &bytes)?;
    Ok(Tensor::from_storage_buffer(buf, shape, dtype))
}

struct DiagEmbedBackward {
    input: SavedSlot<Tensor>,
    offset: isize,
    dim1: usize,
    dim2: usize,
}

impl GradNode for DiagEmbedBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let gx = grad_output
            .diagonal(self.offset, self.dim1 as isize, self.dim2 as isize)?
            .contiguous()?;
        Ok(vec![Some(gx)])
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

fn to_logical_bool(x: &Tensor) -> FireResult<Tensor> {
    if x.dtype().is_complex() {
        no_grad(|| {
            x.real()?
                .ne_scalar(0.0)?
                .logical_or(&x.imag()?.ne_scalar(0.0)?)
        })
    } else if x.dtype() == DType::Bool {
        Ok(x.clone())
    } else {
        no_grad(|| x.to_dtype(DType::Bool))
    }
}

fn int_sgn(x: &Tensor) -> FireResult<Tensor> {
    if x.device() == Device::Meta || x.numel() == 0 {
        return Tensor::zeros(x.dims(), x.dtype(), x.device());
    }
    crate::record_host_fallback(x.device());
    let bytes = x.to_bytes()?;
    if x.dtype() == DType::U64 {
        let mut out = Vec::with_capacity(checked_byte_len(x.numel(), DType::U64)?);
        for &c in bytes.as_chunks::<8>().0 {
            let s: u64 = u64::from(u64::from_le_bytes(c) != 0);
            out.extend_from_slice(&s.to_le_bytes());
        }
        return Tensor::from_bytes(&out, x.dims(), DType::U64, x.device());
    }
    let vals = decode_bytes_to_i64(&bytes, x.dtype())?;
    let mut out = Vec::with_capacity(checked_byte_len(vals.len(), x.dtype())?);
    for v in vals {
        let (pat, w) = encode_scalar_i64(v.signum(), x.dtype());
        out.extend_from_slice(&pat[..w]);
    }
    Tensor::from_bytes(&out, x.dims(), x.dtype(), x.device())
}

fn complex_isclose(
    a: &Tensor,
    b: &Tensor,
    rtol: f64,
    atol: f64,
    equal_nan: bool,
) -> FireResult<Tensor> {
    let a_re = real(a)?;
    let a_im = imag(a)?;
    let b_re = real(b)?;
    let b_im = imag(b)?;
    let exact_eq = a_re
        .eq_tensor(&b_re)?
        .logical_and(&a_im.eq_tensor(&b_im)?)?;
    let diff_abs = complex_abs(&complex_sub(a, b)?)?;
    let b_abs = complex_abs(b)?;
    let real_dt = b_abs.dtype();
    let dev = b_abs.device();
    let rtol_t = Tensor::full_with_dtype(&[], rtol, real_dt, dev)?;
    let atol_t = Tensor::full_with_dtype(&[], atol, real_dt, dev)?;
    let tol = atol_t.add(&rtol_t.mul(&b_abs)?)?;
    let within_tol = isfinite(&diff_abs)?.logical_and(&diff_abs.le_tensor(&tol)?)?;
    let mut close = exact_eq.logical_or(&within_tol)?;
    if equal_nan {
        let a_nan = a_re.isnan()?.logical_or(&a_im.isnan()?)?;
        let b_nan = b_re.isnan()?.logical_or(&b_im.isnan()?)?;
        close = close.logical_or(&a_nan.logical_and(&b_nan)?)?;
    }
    Ok(close)
}

fn run_pred_op(x: &Tensor, op: DropinPredOp, name: &str) -> FireResult<Tensor> {
    if x.dtype().is_complex() {
        if matches!(op, DropinPredOp::IsFinite) {
            return no_grad(|| isfinite(&real(x)?)?.logical_and(&isfinite(&imag(x)?)?));
        }
        return Err(FireError::DTypeMismatch(format!(
            "{name}() is not supported for complex dtype {}",
            x.dtype()
        )));
    }
    if x.device() != Device::Meta && x.numel() == 0 {
        return Tensor::from_bool(&[], x.dims(), x.device());
    }
    let buf = x.with_view(|vx| run_dropin_pred(op, vx))?;
    Ok(Tensor::from_storage_buffer(
        buf,
        x.shape().clone(),
        DType::Bool,
    ))
}

// ============================================================================
// Global RNG Tensor Accessors
// ============================================================================

/// Returns a 1-D `[16]` `DType::U8` CPU tensor capturing the process-wide default RNG state
/// (`torch.get_rng_state`).
pub fn get_rng_state() -> FireResult<Tensor> {
    let bytes = fire_types::get_rng_state_bytes();
    Tensor::from_bytes(&bytes, &[16], DType::U8, Device::Cpu)
}

/// Restores the process-wide default RNG state from a 16-element `DType::U8` tensor previously
/// returned by [`get_rng_state`] (`torch.set_rng_state`).
pub fn set_rng_state(state: &Tensor) -> FireResult<()> {
    if state.dtype() != DType::U8 {
        return Err(FireError::DTypeMismatch(format!(
            "set_rng_state() requires DType::U8 tensor, got {}",
            state.dtype()
        )));
    }
    if state.numel() != 16 {
        return Err(FireError::InvalidArgument(format!(
            "set_rng_state() requires exactly 16 elements, got {} (shape {})",
            state.numel(),
            state.shape()
        )));
    }
    if state.device() == Device::Meta {
        return Err(FireError::InvalidArgument(
            "set_rng_state() cannot read RNG state from a Meta tensor".into(),
        ));
    }
    let bytes = state.to_bytes()?;
    fire_types::set_rng_state_bytes(&bytes)
}

// ============================================================================
// Factories & Matrix-Index Helpers
// ============================================================================

/// Creates a 2-D tensor of shape `[n, m.unwrap_or(n)]` with ones on the main diagonal and zeros
/// elsewhere (`torch.eye`), supporting `n == 0` / `m == 0`, all dtypes, and `Device::Meta`.
pub fn eye(n: usize, m: Option<usize>, dtype: DType, device: Device) -> FireResult<Tensor> {
    let cols = m.unwrap_or(n);
    let shape = Shape::try_new(&[n, cols])?;
    let numel = shape.numel();
    let byte_len = checked_byte_len(numel, dtype)?;
    if device == Device::Meta {
        let buf = StorageBuffer::alloc_zeroed(Device::Meta, byte_len)?;
        return Ok(Tensor::from_storage_buffer(buf, shape, dtype));
    }
    if numel == 0 {
        let buf = StorageBuffer::alloc_zeroed(device, 0)?;
        return Ok(Tensor::from_storage_buffer(buf, shape, dtype));
    }
    let (one_pat, width) = encode_scalar(1.0, dtype);
    let mut bytes = vec![0u8; byte_len];
    let diag_len = n.min(cols);
    for i in 0..diag_len {
        let off = (i * cols + i) * width;
        bytes[off..off + width].copy_from_slice(&one_pat[..width]);
    }
    let buf = StorageBuffer::from_bytes(device, &bytes)?;
    Ok(Tensor::from_storage_buffer(buf, shape, dtype))
}

/// Returns a random permutation of integers `0..n` using an unbiased Fisher-Yates shuffle
/// (`torch.randperm`), drawing from `generator` or the unified process-wide default generator.
pub fn randperm(
    n: usize,
    generator: Option<&mut Generator>,
    dtype: DType,
    device: Device,
) -> FireResult<Tensor> {
    validate_randperm_dtype(n, dtype)?;
    let shape = Shape::try_new(&[n])?;
    let byte_len = checked_byte_len(n, dtype)?;
    if device == Device::Meta {
        let buf = StorageBuffer::alloc_zeroed(Device::Meta, byte_len)?;
        return Ok(Tensor::from_storage_buffer(buf, shape, dtype));
    }
    if n == 0 {
        let buf = StorageBuffer::alloc_zeroed(device, 0)?;
        return Ok(Tensor::from_storage_buffer(buf, shape, dtype));
    }
    let mut perm: Vec<usize> = (0..n).collect();
    with_opt_generator(generator, |rng| {
        shuffle_fisher_yates(&mut perm, rng);
        Ok(())
    })?;
    let mut bytes = Vec::with_capacity(byte_len);
    if dtype.is_integer() {
        for v in perm {
            let (pat, width) = encode_scalar_i64(v as i64, dtype);
            bytes.extend_from_slice(&pat[..width]);
        }
    } else {
        for v in perm {
            let (pat, width) = encode_scalar(v as f64, dtype);
            bytes.extend_from_slice(&pat[..width]);
        }
    }
    let buf = StorageBuffer::from_bytes(device, &bytes)?;
    Ok(Tensor::from_storage_buffer(buf, shape, dtype))
}

/// Allocates a tensor with the same shape as `input` filled with uniform samples in `[0, 1)`
/// (`torch.rand_like`).
pub fn rand_like(
    input: &Tensor,
    dtype: Option<DType>,
    device: Option<Device>,
    generator: Option<&mut Generator>,
) -> FireResult<Tensor> {
    sample_float_like(input, dtype, device, generator, false)
}

/// Allocates a tensor with the same shape as `input` filled with standard normal `N(0, 1)` samples
/// (`torch.randn_like`).
pub fn randn_like(
    input: &Tensor,
    dtype: Option<DType>,
    device: Option<Device>,
    generator: Option<&mut Generator>,
) -> FireResult<Tensor> {
    sample_float_like(input, dtype, device, generator, true)
}

/// Allocates a tensor with the same shape as `input` filled with uniform integers in `[low, high)`
/// (`torch.randint_like`).
pub fn randint_like(
    input: &Tensor,
    low: i64,
    high: i64,
    dtype: Option<DType>,
    device: Option<Device>,
    generator: Option<&mut Generator>,
) -> FireResult<Tensor> {
    let target_dtype = dtype.unwrap_or(input.dtype());
    let target_device = device.unwrap_or(input.device());
    if target_dtype.is_integer() {
        return with_opt_generator(generator, |rng| {
            Tensor::randint_with_gen(input.dims(), low, high, target_dtype, rng, target_device)
        });
    }
    if !target_dtype.is_floating_point() {
        return Err(FireError::DTypeMismatch(format!(
            "randint_like() requires integer or floating-point dtype, got {target_dtype}"
        )));
    }
    if low >= high {
        return Err(FireError::InvalidArgument(format!(
            "randint_like(): low ({low}) must be less than high ({high})"
        )));
    }
    let shape = Shape::try_new(input.dims())?;
    let numel = shape.numel();
    let byte_len = checked_byte_len(numel, target_dtype)?;
    if target_device == Device::Meta {
        let buf = StorageBuffer::alloc_zeroed(Device::Meta, byte_len)?;
        return Ok(Tensor::from_storage_buffer(buf, shape, target_dtype));
    }
    let bytes = with_opt_generator(generator, |rng| {
        let mut out = Vec::with_capacity(byte_len);
        for _ in 0..numel {
            let v = rng.next_i64_range(low, high);
            let (pat, width) = encode_scalar_i64(v, target_dtype);
            out.extend_from_slice(&pat[..width]);
        }
        Ok(out)
    })?;
    let buf = StorageBuffer::from_bytes(target_device, &bytes)?;
    Ok(Tensor::from_storage_buffer(buf, shape, target_dtype))
}

/// Creates a 1-D tensor of `steps` logarithmically spaced values from `base^start` to `base^end`
/// inclusive (`torch.logspace`).
pub fn logspace(
    start: f64,
    end: f64,
    steps: usize,
    base: f64,
    dtype: DType,
    device: Device,
) -> FireResult<Tensor> {
    let shape = Shape::try_new(&[steps])?;
    let byte_len = checked_byte_len(steps, dtype)?;
    if device == Device::Meta {
        let buf = StorageBuffer::alloc_zeroed(Device::Meta, byte_len)?;
        return Ok(Tensor::from_storage_buffer(buf, shape, dtype));
    }
    if steps == 0 {
        let buf = StorageBuffer::alloc_zeroed(device, 0)?;
        return Ok(Tensor::from_storage_buffer(buf, shape, dtype));
    }
    let mut bytes = Vec::with_capacity(byte_len);
    if steps == 1 {
        let (pat, width) = encode_scalar(base.powf(start), dtype);
        bytes.extend_from_slice(&pat[..width]);
    } else {
        let denom = (steps - 1) as f64;
        for i in 0..steps {
            let exp = if i == 0 {
                start
            } else if i + 1 == steps {
                end
            } else {
                start + (i as f64) * (end - start) / denom
            };
            let (pat, width) = encode_scalar(base.powf(exp), dtype);
            bytes.extend_from_slice(&pat[..width]);
        }
    }
    let buf = StorageBuffer::from_bytes(device, &bytes)?;
    Ok(Tensor::from_storage_buffer(buf, shape, dtype))
}

/// Returns the `[2, K]` row-major coordinates `(r, c)` of the lower triangular part of a
/// `row x col` matrix where `c <= r + offset` (`torch.tril_indices`).
pub fn tril_indices(
    row: usize,
    col: usize,
    offset: isize,
    dtype: DType,
    device: Device,
) -> FireResult<Tensor> {
    tri_indices_impl(row, col, offset, dtype, device, false)
}

/// Returns the `[2, K]` row-major coordinates `(r, c)` of the upper triangular part of a
/// `row x col` matrix where `c >= r + offset` (`torch.triu_indices`).
pub fn triu_indices(
    row: usize,
    col: usize,
    offset: isize,
    dtype: DType,
    device: Device,
) -> FireResult<Tensor> {
    tri_indices_impl(row, col, offset, dtype, device, true)
}

/// Embeds the last dimension of `input` as the `offset`-th diagonal across output dimensions
/// `(dim1, dim2)` (`torch.diag_embed`), with full autograd backward extracting `diagonal(offset, dim1, dim2)`.
pub fn diag_embed(input: &Tensor, offset: isize, dim1: isize, dim2: isize) -> FireResult<Tensor> {
    let rank = input.rank();
    if rank == 0 {
        return Err(FireError::ShapeMismatch(
            "diag_embed() requires a tensor with at least 1 dimension, got 0D scalar".into(),
        ));
    }
    let d1 = input.shape().resolve_insertion_dim(dim1)?;
    let d2 = input.shape().resolve_insertion_dim(dim2)?;
    if d1 == d2 {
        return Err(FireError::InvalidArgument(format!(
            "diag_embed(): dim1 ({dim1}) and dim2 ({dim2}) cannot be identical"
        )));
    }
    let in_dims = input.dims();
    let diag_len = in_dims[rank - 1];
    let mat_size = diag_len.checked_add(offset.unsigned_abs()).ok_or_else(|| {
        FireError::InvalidArgument("diag_embed(): output dimension overflow".into())
    })?;
    let out_rank = rank + 1;
    let mut out_dims = Vec::with_capacity(out_rank);
    let mut batch_iter = in_dims[..rank - 1].iter().copied();
    for axis in 0..out_rank {
        if axis == d1 || axis == d2 {
            out_dims.push(mat_size);
        } else {
            let dim = batch_iter.next().ok_or_else(|| {
                FireError::BackendError("diag_embed(): internal batch dim count mismatch".into())
            })?;
            out_dims.push(dim);
        }
    }
    let out_shape = Shape::try_new(&out_dims)?;

    let raw_out = no_grad(|| -> FireResult<Tensor> {
        let out = Tensor::zeros(out_shape.dims(), input.dtype(), input.device())?;
        if input.numel() > 0 {
            let diag_view = out.diagonal(offset, d1 as isize, d2 as isize)?;
            diag_view.copy_(input)?;
        }
        Ok(out)
    })?;

    if is_grad_enabled() && input.requires_grad() && input.dtype().supports_autograd() {
        let node = DiagEmbedBackward {
            input: SavedSlot::new(input.clone()),
            offset,
            dim1: d1,
            dim2: d2,
        };
        Ok(raw_out.attach_grad_fn(Arc::new(node)))
    } else {
        Ok(raw_out)
    }
}

/// Flattens `input` to 1-D and embeds it onto diagonal `offset` of a 2-D matrix (`torch.diagflat`),
/// preserving reverse-mode autograd.
pub fn diagflat(input: &Tensor, offset: isize) -> FireResult<Tensor> {
    let flat = input.reshape(&[input.numel()])?;
    diag_embed(&flat, offset, 0, 1)
}

/// Converts a tensor of flat C-order indices into a `Vec<Tensor>` of `DType::I64` coordinate
/// tensors matching `indices.shape()` for target `shape` (`torch.unravel_index`).
pub fn unravel_index(indices: &Tensor, shape: &[usize]) -> FireResult<Vec<Tensor>> {
    if !indices.dtype().is_integer() {
        return Err(FireError::DTypeMismatch(format!(
            "unravel_index() requires integer indices, got {}",
            indices.dtype()
        )));
    }
    let mut total_numel: usize = 1;
    for &d in shape {
        if d == 0 {
            return Err(FireError::InvalidArgument(format!(
                "unravel_index(): shape {shape:?} cannot contain a 0-sized dimension"
            )));
        }
        total_numel = total_numel.checked_mul(d).ok_or_else(|| {
            FireError::InvalidArgument(format!(
                "unravel_index(): shape {shape:?} numel overflows usize"
            ))
        })?;
    }
    let dev = indices.device();
    if dev == Device::Meta {
        return (0..shape.len())
            .map(|_| Tensor::zeros(indices.dims(), DType::I64, Device::Meta))
            .collect();
    }
    if indices.numel() == 0 {
        return (0..shape.len())
            .map(|_| Tensor::from_i64(&[], indices.dims(), dev))
            .collect();
    }

    crate::record_host_fallback(dev);
    let raw = indices.to_bytes()?;
    let vals = decode_bytes_to_i64(&raw, indices.dtype())?;
    let mut coords: Vec<Vec<i64>> = (0..shape.len())
        .map(|_| Vec::with_capacity(vals.len()))
        .collect();

    for &v in &vals {
        if v < 0 {
            return Err(FireError::OutOfBounds(format!(
                "unravel_index(): index {v} is out of bounds for shape {shape:?} (negative)"
            )));
        }
        let mut rem = usize::try_from(v).map_err(|_| {
            FireError::OutOfBounds(format!(
                "unravel_index(): index {v} overflows usize for shape {shape:?}"
            ))
        })?;
        if rem >= total_numel {
            return Err(FireError::OutOfBounds(format!(
                "unravel_index(): index {v} is out of bounds for shape {shape:?} (numel {total_numel})"
            )));
        }
        for (&dim_sz, dim_coords) in shape.iter().zip(coords.iter_mut()).rev() {
            let coord = rem % dim_sz;
            rem /= dim_sz;
            let coord_i64 = i64::try_from(coord).map_err(|_| {
                FireError::OutOfBounds(format!("unravel_index(): coordinate {coord} overflows i64"))
            })?;
            dim_coords.push(coord_i64);
        }
    }

    coords
        .iter()
        .map(|dim_coords| Tensor::from_i64(dim_coords, indices.dims(), dev))
        .collect()
}

// ============================================================================
// Predicates & Comparisons
// ============================================================================

/// Elementwise finiteness test (`!isnan(x) && !isinf(x)`), returning `DType::Bool` (`torch.isfinite`).
pub fn isfinite(x: &Tensor) -> FireResult<Tensor> {
    run_pred_op(x, DropinPredOp::IsFinite, "isfinite")
}

/// Elementwise positive infinity test (`x == +Inf`), returning `DType::Bool` (`torch.isposinf`).
pub fn isposinf(x: &Tensor) -> FireResult<Tensor> {
    run_pred_op(x, DropinPredOp::IsPosInf, "isposinf")
}

/// Elementwise negative infinity test (`x == -Inf`), returning `DType::Bool` (`torch.isneginf`).
pub fn isneginf(x: &Tensor) -> FireResult<Tensor> {
    run_pred_op(x, DropinPredOp::IsNegInf, "isneginf")
}

/// Elementwise IEEE-754 / signed-integer sign-bit test (detects `-0.0`), returning `DType::Bool`
/// (`torch.signbit`).
pub fn signbit(x: &Tensor) -> FireResult<Tensor> {
    run_pred_op(x, DropinPredOp::SignBit, "signbit")
}

/// Exact mathematical equality between a lossless integer in `i64::MIN..=u64::MAX` and an
/// IEEE-754 `f64` without lossy rounding.
#[inline]
fn eq_i128_f64(a: i128, b: f64) -> bool {
    if !b.is_finite() || b.fract() != 0.0 {
        return false;
    }
    const MIN_I64: f64 = -9_223_372_036_854_775_808.0; // -2^63 (exact in f64)
    const TWO_POW_64: f64 = 18_446_744_073_709_551_616.0; // +2^64 (exact in f64, strictly > u64::MAX)
    if !(MIN_I64..TWO_POW_64).contains(&b) {
        return false;
    }
    a == (b as i128)
}

/// Lossless decoded values for cross-dtype exact equality in [`tensor_equal`].
enum EqualValues {
    Int(Vec<i128>),
    Float(Vec<f64>),
    Complex(Vec<(f64, f64)>),
}

impl EqualValues {
    fn decode(t: &Tensor) -> FireResult<Self> {
        let dt = t.dtype();
        if dt.is_complex() {
            Ok(Self::Complex(t.to_c128_vec()?))
        } else if dt.is_floating_point() {
            Ok(Self::Float(decode_bytes_to_f64(&t.to_bytes()?, dt)?))
        } else {
            Ok(Self::Int(decode_bytes_to_i128(&t.to_bytes()?, dt)?))
        }
    }

    fn equal(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Int(a), Self::Int(b)) => a == b,
            (Self::Float(a), Self::Float(b)) => {
                a.len() == b.len() && a.iter().zip(b).all(|(&x, &y)| x == y)
            }
            (Self::Complex(a), Self::Complex(b)) => {
                a.len() == b.len()
                    && a.iter()
                        .zip(b)
                        .all(|(&(ar, ai), &(br, bi))| ar == br && ai == bi)
            }
            (Self::Int(a), Self::Float(b)) => {
                a.len() == b.len() && a.iter().zip(b).all(|(&x, &y)| eq_i128_f64(x, y))
            }
            (Self::Float(a), Self::Int(b)) => {
                a.len() == b.len() && a.iter().zip(b).all(|(&x, &y)| eq_i128_f64(y, x))
            }
            (Self::Complex(a), Self::Float(b)) => {
                a.len() == b.len() && a.iter().zip(b).all(|(&(ar, ai), &y)| ai == 0.0 && ar == y)
            }
            (Self::Float(a), Self::Complex(b)) => {
                a.len() == b.len() && a.iter().zip(b).all(|(&x, &(br, bi))| bi == 0.0 && x == br)
            }
            (Self::Complex(a), Self::Int(b)) => {
                a.len() == b.len()
                    && a.iter()
                        .zip(b)
                        .all(|(&(ar, ai), &y)| ai == 0.0 && eq_i128_f64(y, ar))
            }
            (Self::Int(a), Self::Complex(b)) => {
                a.len() == b.len()
                    && a.iter()
                        .zip(b)
                        .all(|(&x, &(br, bi))| bi == 0.0 && eq_i128_f64(x, br))
            }
        }
    }
}

/// Elementwise real, integer, bool, or complex sign (`self.sign()` for real floats, `-1/0/1` for
/// integers, clone for `Bool`, and `z / |z|` with `0 + 0i` at `z == 0` and `NaN + NaN*i` for
/// non-finite components on `Complex64`/`Complex128`) (`torch.sgn`).
pub fn sgn(x: &Tensor) -> FireResult<Tensor> {
    if x.dtype() == DType::Bool {
        return x.clone_tensor();
    }
    if x.dtype().is_complex() {
        let r = complex_abs(x)?;
        let is_zero = no_grad(|| r.eq_scalar(0.0))?;
        let nonfinite = no_grad(|| isfinite(x)?.logical_not())?;
        let safe_r = r.masked_fill(&is_zero, 1.0)?;
        let out_re = real(x)?
            .div(&safe_r)?
            .masked_fill(&is_zero, 0.0)?
            .masked_fill(&nonfinite, f64::NAN)?;
        let out_im = imag(x)?
            .div(&safe_r)?
            .masked_fill(&is_zero, 0.0)?
            .masked_fill(&nonfinite, f64::NAN)?;
        return complex(&out_re, &out_im);
    }
    if x.dtype().is_integer() {
        return int_sgn(x);
    }
    x.sign()
}

/// Broadcasted elementwise logical exclusive-OR (`bool(a) ^ bool(b)`) returning `DType::Bool`
/// (`torch.logical_xor`).
pub fn logical_xor(a: &Tensor, b: &Tensor) -> FireResult<Tensor> {
    validate_same_device("logical_xor", a, b)?;
    let out_shape = Shape::broadcast(a.shape(), b.shape())?;
    if a.dtype().is_complex() || b.dtype().is_complex() {
        let a_bool = to_logical_bool(a)?;
        let b_bool = to_logical_bool(b)?;
        return logical_xor(&a_bool, &b_bool);
    }
    if a.device() != Device::Meta && out_shape.numel() == 0 {
        return Tensor::from_bool(&[], out_shape.dims(), a.device());
    }
    let (lhs, rhs) = if a.dtype() == b.dtype() {
        (a.clone(), b.clone())
    } else {
        (to_logical_bool(a)?, to_logical_bool(b)?)
    };
    let buf = Tensor::with_two_views(&lhs, &rhs, |va, vb| run_logical_xor(va, vb, &out_shape))?;
    Ok(Tensor::from_storage_buffer(buf, out_shape, DType::Bool))
}

/// Broadcasted elementwise approximate equality `|a - b| <= atol + rtol * |b|` returning
/// `DType::Bool` (`torch.isclose`).
pub fn isclose(
    a: &Tensor,
    b: &Tensor,
    rtol: f64,
    atol: f64,
    equal_nan: bool,
) -> FireResult<Tensor> {
    validate_same_device("isclose", a, b)?;
    validate_same_dtype("isclose", a, b)?;
    let out_shape = Shape::broadcast(a.shape(), b.shape())?;
    if a.dtype().is_complex() {
        if a.device() == Device::Meta {
            return Tensor::zeros(out_shape.dims(), DType::Bool, Device::Meta);
        }
        if out_shape.numel() == 0 {
            return Tensor::from_bool(&[], out_shape.dims(), a.device());
        }
        return no_grad(|| complex_isclose(a, b, rtol, atol, equal_nan));
    }
    if a.device() != Device::Meta && out_shape.numel() == 0 {
        return Tensor::from_bool(&[], out_shape.dims(), a.device());
    }
    let buf = Tensor::with_two_views(a, b, |va, vb| {
        run_isclose(va, vb, &out_shape, rtol, atol, equal_nan)
    })?;
    Ok(Tensor::from_storage_buffer(buf, out_shape, DType::Bool))
}

/// Returns `true` if all broadcasted elements of `a` and `b` satisfy [`isclose`] (`torch.allclose`).
pub fn allclose(a: &Tensor, b: &Tensor, rtol: f64, atol: f64, equal_nan: bool) -> FireResult<bool> {
    validate_same_device("allclose", a, b)?;
    validate_same_dtype("allclose", a, b)?;
    if a.device() == Device::Meta {
        return Err(FireError::InvalidArgument(
            "Cannot call allclose() on a Meta tensor".into(),
        ));
    }
    isclose(a, b, rtol, atol, equal_nan)?.all()
}

/// Returns `true` if `a` and `b` have identical shape and elementwise exact values
/// (`torch.equal`).
///
/// Follows IEEE-754 equality (`NaN != NaN`, `-0.0 == +0.0`), returns `Ok(false)` when shapes
/// differ, returns `Ok(true)` for same-shape empty tensors regardless of dtype, and compares
/// differing dtypes element-by-element without `i64`/`f64` rounding loss.
pub fn tensor_equal(a: &Tensor, b: &Tensor) -> FireResult<bool> {
    validate_same_device("tensor_equal", a, b)?;
    if a.device() == Device::Meta {
        return Err(FireError::InvalidArgument(
            "Cannot call tensor_equal() on a Meta tensor".into(),
        ));
    }
    if a.shape() != b.shape() {
        return Ok(false);
    }
    if a.numel() == 0 {
        return Ok(true);
    }
    if a.dtype() != b.dtype() {
        crate::record_host_fallback(a.device());
        let av = EqualValues::decode(a)?;
        let bv = EqualValues::decode(b)?;
        return Ok(av.equal(&bv));
    }
    if a.dtype().is_complex() {
        crate::record_host_fallback(a.device());
        return match a.dtype() {
            DType::Complex64 => Ok(a
                .to_c64_vec()?
                .iter()
                .zip(b.to_c64_vec()?)
                .all(|(&(ar, ai), (br, bi))| ar == br && ai == bi)),
            DType::Complex128 => Ok(a
                .to_c128_vec()?
                .iter()
                .zip(b.to_c128_vec()?)
                .all(|(&(ar, ai), (br, bi))| ar == br && ai == bi)),
            other => Err(FireError::DTypeMismatch(format!(
                "tensor_equal(): unexpected complex dtype {other}"
            ))),
        };
    }
    if a.device() == Device::Cpu {
        let ab = a.to_bytes()?;
        let bb = b.to_bytes()?;
        return match a.dtype() {
            DType::I64
            | DType::I32
            | DType::I16
            | DType::I8
            | DType::U64
            | DType::U32
            | DType::U16
            | DType::U8 => Ok(ab == bb),
            DType::Bool => Ok(ab.iter().zip(&bb).all(|(&x, &y)| (x != 0) == (y != 0))),
            _ => {
                let av = decode_bytes_to_f64(&ab, a.dtype())?;
                let bv = decode_bytes_to_f64(&bb, b.dtype())?;
                Ok(av.iter().zip(&bv).all(|(&x, &y)| x == y))
            }
        };
    }
    a.eq_tensor(b)?.all()
}

// ============================================================================
// `impl Tensor` Forwarding Methods
// ============================================================================

impl Tensor {
    /// Returns a 1-D `[16]` `DType::U8` CPU tensor containing the default RNG state.
    pub fn get_rng_state() -> FireResult<Self> {
        get_rng_state()
    }

    /// Restores the process-wide default RNG state from a 16-element `DType::U8` tensor.
    pub fn set_rng_state(state: &Tensor) -> FireResult<()> {
        set_rng_state(state)
    }

    /// Creates a 2-D identity-diagonal tensor of shape `[n, m.unwrap_or(n)]`.
    pub fn eye(n: usize, m: Option<usize>, dtype: DType, device: Device) -> FireResult<Self> {
        eye(n, m, dtype, device)
    }

    /// Returns a random permutation of `0..n` using `generator` or the default global generator.
    pub fn randperm(
        n: usize,
        generator: Option<&mut Generator>,
        dtype: DType,
        device: Device,
    ) -> FireResult<Self> {
        randperm(n, generator, dtype, device)
    }

    /// Allocates a tensor matching `self`'s shape filled with uniform `[0, 1)` samples.
    pub fn rand_like(
        &self,
        dtype: Option<DType>,
        device: Option<Device>,
        generator: Option<&mut Generator>,
    ) -> FireResult<Self> {
        rand_like(self, dtype, device, generator)
    }

    /// Allocates a tensor matching `self`'s shape filled with standard normal `N(0, 1)` samples.
    pub fn randn_like(
        &self,
        dtype: Option<DType>,
        device: Option<Device>,
        generator: Option<&mut Generator>,
    ) -> FireResult<Self> {
        randn_like(self, dtype, device, generator)
    }

    /// Allocates a tensor matching `self`'s shape filled with uniform integers in `[low, high)`.
    pub fn randint_like(
        &self,
        low: i64,
        high: i64,
        dtype: Option<DType>,
        device: Option<Device>,
        generator: Option<&mut Generator>,
    ) -> FireResult<Self> {
        randint_like(self, low, high, dtype, device, generator)
    }

    /// Creates a 1-D tensor of `steps` logarithmically spaced values from `base^start` to `base^end`.
    pub fn logspace(
        start: f64,
        end: f64,
        steps: usize,
        base: f64,
        dtype: DType,
        device: Device,
    ) -> FireResult<Self> {
        logspace(start, end, steps, base, dtype, device)
    }

    /// Returns `[2, K]` row-major lower-triangular indices of a `row x col` matrix with `offset`.
    pub fn tril_indices(
        row: usize,
        col: usize,
        offset: isize,
        dtype: DType,
        device: Device,
    ) -> FireResult<Self> {
        tril_indices(row, col, offset, dtype, device)
    }

    /// Returns `[2, K]` row-major upper-triangular indices of a `row x col` matrix with `offset`.
    pub fn triu_indices(
        row: usize,
        col: usize,
        offset: isize,
        dtype: DType,
        device: Device,
    ) -> FireResult<Self> {
        triu_indices(row, col, offset, dtype, device)
    }

    /// Embeds the last dimension of `self` onto the `offset`-th diagonal across `(dim1, dim2)`.
    pub fn diag_embed(&self, offset: isize, dim1: isize, dim2: isize) -> FireResult<Self> {
        diag_embed(self, offset, dim1, dim2)
    }

    /// Flattens `self` and embeds it onto diagonal `offset` of a 2-D matrix.
    pub fn diagflat(&self, offset: isize) -> FireResult<Self> {
        diagflat(self, offset)
    }

    /// Converts flat C-order indices in `self` into `DType::I64` coordinate tensors for `shape`.
    pub fn unravel_index(&self, shape: &[usize]) -> FireResult<Vec<Self>> {
        unravel_index(self, shape)
    }

    /// Elementwise finiteness predicate returning `DType::Bool`.
    pub fn isfinite(&self) -> FireResult<Self> {
        isfinite(self)
    }

    /// Elementwise positive infinity predicate returning `DType::Bool`.
    pub fn isposinf(&self) -> FireResult<Self> {
        isposinf(self)
    }

    /// Elementwise negative infinity predicate returning `DType::Bool`.
    pub fn isneginf(&self) -> FireResult<Self> {
        isneginf(self)
    }

    /// Elementwise sign-bit predicate (detecting `-0.0`) returning `DType::Bool`.
    pub fn signbit(&self) -> FireResult<Self> {
        signbit(self)
    }

    /// Elementwise real or complex sign (`z / |z|` with `0 + 0i` at `z == 0`).
    pub fn sgn(&self) -> FireResult<Self> {
        sgn(self)
    }

    /// Broadcasted elementwise logical exclusive-OR returning `DType::Bool`.
    pub fn logical_xor(&self, other: &Tensor) -> FireResult<Self> {
        logical_xor(self, other)
    }

    /// Broadcasted elementwise approximate equality returning `DType::Bool`.
    pub fn isclose(
        &self,
        other: &Tensor,
        rtol: f64,
        atol: f64,
        equal_nan: bool,
    ) -> FireResult<Self> {
        isclose(self, other, rtol, atol, equal_nan)
    }

    /// Returns `true` if all broadcasted elements satisfy [`Self::isclose`].
    pub fn allclose(
        &self,
        other: &Tensor,
        rtol: f64,
        atol: f64,
        equal_nan: bool,
    ) -> FireResult<bool> {
        allclose(self, other, rtol, atol, equal_nan)
    }

    /// Exact tensor equality matching `torch.equal` (`NaN != NaN`, `-0.0 == +0.0`).
    pub fn tensor_equal(&self, other: &Tensor) -> FireResult<bool> {
        tensor_equal(self, other)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;

    static RNG_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn rng_state_tensor_roundtrip_and_validation() {
        let _guard = RNG_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let saved_before = fire_types::get_rng_state_bytes();

        fire_types::manual_seed(77);
        let st = Tensor::get_rng_state().expect("get_rng_state");
        assert_eq!(st.dims(), &[16]);
        assert_eq!(st.dtype(), DType::U8);
        assert_eq!(st.device(), Device::Cpu);

        let a = Tensor::randperm(12, None, DType::I64, Device::Cpu).expect("randperm 1");
        assert!(Tensor::set_rng_state(&st).is_ok());
        let b = Tensor::randperm(12, None, DType::I64, Device::Cpu).expect("randperm 2");
        assert!(a.tensor_equal(&b).expect("equal"));

        let wrong_dtype = Tensor::zeros(&[16], DType::I32, Device::Cpu).expect("wrong dtype");
        assert!(matches!(
            Tensor::set_rng_state(&wrong_dtype),
            Err(FireError::DTypeMismatch(_))
        ));
        let wrong_len = Tensor::zeros(&[8], DType::U8, Device::Cpu).expect("wrong len");
        assert!(matches!(
            Tensor::set_rng_state(&wrong_len),
            Err(FireError::InvalidArgument(_))
        ));
        let meta_state = Tensor::zeros(&[16], DType::U8, Device::Meta).expect("meta state");
        assert!(matches!(
            Tensor::set_rng_state(&meta_state),
            Err(FireError::InvalidArgument(_))
        ));

        let _ = fire_types::set_rng_state_bytes(&saved_before);
    }

    #[test]
    fn eye_rectangular_zero_all_dtypes_and_meta() {
        let e3 = Tensor::eye(3, None, DType::F32, Device::Cpu).expect("eye 3x3");
        assert_eq!(e3.dims(), &[3, 3]);
        assert_eq!(
            e3.to_f32_vec().expect("f32"),
            vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        );

        let e24 = Tensor::eye(2, Some(4), DType::I64, Device::Cpu).expect("eye 2x4");
        assert_eq!(e24.dims(), &[2, 4]);
        assert_eq!(e24.to_i64_vec().expect("i64"), vec![1, 0, 0, 0, 0, 1, 0, 0]);

        let eb = Tensor::eye(2, Some(2), DType::Bool, Device::Cpu).expect("eye bool");
        assert_eq!(
            eb.to_bool_vec().expect("bool"),
            vec![true, false, false, true]
        );

        let e0 = Tensor::eye(0, Some(3), DType::F32, Device::Cpu).expect("eye 0x3");
        assert_eq!(e0.dims(), &[0, 3]);
        assert_eq!(e0.numel(), 0);

        let em = Tensor::eye(4, Some(5), DType::BF16, Device::Meta).expect("eye meta");
        assert_eq!(em.dims(), &[4, 5]);
        assert_eq!(em.device(), Device::Meta);
    }

    #[test]
    fn randperm_and_rand_like_variants() {
        let mut g1 = Generator::new(101);
        let mut g2 = Generator::new(101);
        let p1 = Tensor::randperm(10, Some(&mut g1), DType::I64, Device::Cpu).expect("p1");
        let p2 = Tensor::randperm(10, Some(&mut g2), DType::I64, Device::Cpu).expect("p2");
        assert!(p1.tensor_equal(&p2).expect("det perm"));
        let mut sorted = p1.to_i64_vec().expect("vals");
        sorted.sort_unstable();
        assert_eq!(sorted, (0..10).collect::<Vec<i64>>());

        let pm = Tensor::randperm(8, None, DType::F32, Device::Meta).expect("meta perm");
        assert_eq!(pm.dims(), &[8]);
        assert_eq!(pm.device(), Device::Meta);
        assert!(matches!(
            Tensor::randperm(300, None, DType::U8, Device::Cpu),
            Err(FireError::InvalidArgument(_))
        ));

        let template = Tensor::zeros(&[2, 3], DType::F32, Device::Cpu).expect("template");
        let mut g3 = Generator::new(55);
        let r = template
            .rand_like(Some(DType::F64), None, Some(&mut g3))
            .expect("rand_like");
        assert_eq!(r.dims(), &[2, 3]);
        assert_eq!(r.dtype(), DType::F64);
        for v in r.to_f64_vec().expect("r vals") {
            assert!((0.0..1.0).contains(&v));
        }

        let rn = template
            .randn_like(None, None, Some(&mut g3))
            .expect("randn_like");
        assert_eq!(rn.dims(), &[2, 3]);
        assert_eq!(rn.dtype(), DType::F32);

        let ri = template
            .randint_like(-3, 7, Some(DType::I32), None, Some(&mut g3))
            .expect("randint_like");
        assert_eq!(ri.dtype(), DType::I32);
        for v in ri.to_i32_vec().expect("ri vals") {
            assert!((-3..7).contains(&v));
        }
    }

    #[test]
    fn logspace_tril_triu_indices_and_unravel_index() {
        let ls0 = Tensor::logspace(0.0, 2.0, 0, 10.0, DType::F64, Device::Cpu).expect("ls0");
        assert_eq!(ls0.dims(), &[0]);

        let ls1 = Tensor::logspace(3.0, 5.0, 1, 2.0, DType::F64, Device::Cpu).expect("ls1");
        assert_eq!(ls1.to_f64_vec().expect("ls1 vals"), vec![8.0]);

        let ls3 = Tensor::logspace(0.0, 2.0, 3, 10.0, DType::F64, Device::Cpu).expect("ls3");
        let v3 = ls3.to_f64_vec().expect("ls3 vals");
        assert!((v3[0] - 1.0).abs() < 1e-12);
        assert!((v3[1] - 10.0).abs() < 1e-12);
        assert!((v3[2] - 100.0).abs() < 1e-12);

        let tl = Tensor::tril_indices(3, 3, 0, DType::I64, Device::Cpu).expect("tril");
        assert_eq!(tl.dims(), &[2, 6]);
        assert_eq!(
            tl.to_i64_vec().expect("tl vals"),
            vec![0, 1, 1, 2, 2, 2, 0, 0, 1, 0, 1, 2]
        );

        let tu = Tensor::triu_indices(3, 3, 1, DType::I64, Device::Cpu).expect("triu");
        assert_eq!(tu.dims(), &[2, 3]);
        assert_eq!(tu.to_i64_vec().expect("tu vals"), vec![0, 0, 1, 1, 2, 2]);

        let tu_meta = Tensor::triu_indices(4, 2, 0, DType::I64, Device::Meta).expect("meta triu");
        assert_eq!(tu_meta.dims(), &[2, 3]);

        let flat = Tensor::from_i64(&[22, 41, 37], &[3], Device::Cpu).expect("flat");
        let coords = flat.unravel_index(&[7, 6]).expect("unravel");
        assert_eq!(coords.len(), 2);
        assert_eq!(coords[0].to_i64_vec().expect("c0"), vec![3, 6, 6]);
        assert_eq!(coords[1].to_i64_vec().expect("c1"), vec![4, 5, 1]);

        assert!(matches!(
            flat.unravel_index(&[7, 0]),
            Err(FireError::InvalidArgument(_))
        ));
        let oob = Tensor::from_i64(&[42], &[1], Device::Cpu).expect("oob");
        assert!(matches!(
            oob.unravel_index(&[7, 6]),
            Err(FireError::OutOfBounds(_))
        ));
        let neg = Tensor::from_i64(&[-1], &[1], Device::Cpu).expect("neg");
        assert!(matches!(
            neg.unravel_index(&[7, 6]),
            Err(FireError::OutOfBounds(_))
        ));
    }

    #[test]
    fn diag_embed_and_diagflat_forward_and_autograd() {
        let x = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)
            .expect("x")
            .with_requires_grad(true);
        let y = x.diag_embed(1, -2, -1).expect("diag_embed");
        assert_eq!(y.dims(), &[2, 3, 3]);
        let roundtrip = y.diagonal(1, -2, -1).expect("diag extract");
        assert_eq!(
            roundtrip.to_f32_vec().expect("rt"),
            vec![1.0, 2.0, 3.0, 4.0]
        );

        let weights = Tensor::arange(1.0, 19.0, 1.0, DType::F32, Device::Cpu)
            .expect("w")
            .reshape(&[2, 3, 3])
            .expect("reshape");
        y.backward_with_grad(weights.clone()).expect("backward");
        let gx = x.grad().expect("x.grad");
        let expected_gx = weights
            .diagonal(1, -2, -1)
            .expect("expected")
            .to_f32_vec()
            .expect("v");
        assert_eq!(gx.to_f32_vec().expect("gx"), expected_gx);

        assert!(matches!(
            x.diag_embed(0, 1, -2),
            Err(FireError::InvalidArgument(_))
        ));

        let x2 = Tensor::from_f32(&[5.0, 6.0, 7.0, 8.0], &[2, 2], Device::Cpu)
            .expect("x2")
            .with_requires_grad(true);
        let df = x2.diagflat(-1).expect("diagflat");
        assert_eq!(df.dims(), &[5, 5]);
        let df_g = Tensor::arange(1.0, 26.0, 1.0, DType::F32, Device::Cpu)
            .expect("df_g")
            .reshape(&[5, 5])
            .expect("df_g reshape");
        df.backward_with_grad(df_g.clone()).expect("df backward");
        let gx2 = x2.grad().expect("x2.grad");
        assert_eq!(gx2.dims(), &[2, 2]);
        assert_eq!(
            gx2.to_f32_vec().expect("gx2"),
            df_g.diagonal(-1, 0, 1)
                .expect("diag")
                .to_f32_vec()
                .expect("v")
        );
    }

    #[test]
    fn predicates_sgn_logical_xor_isclose_allclose_and_equal() {
        let vals = Tensor::from_f32(
            &[
                0.0,
                -0.0,
                1.5,
                -2.5,
                f32::INFINITY,
                f32::NEG_INFINITY,
                f32::NAN,
            ],
            &[7],
            Device::Cpu,
        )
        .expect("vals");
        assert_eq!(
            vals.isfinite().expect("isfinite").to_bool_vec().expect("b"),
            vec![true, true, true, true, false, false, false]
        );
        assert_eq!(
            vals.isposinf().expect("isposinf").to_bool_vec().expect("b"),
            vec![false, false, false, false, true, false, false]
        );
        assert_eq!(
            vals.isneginf().expect("isneginf").to_bool_vec().expect("b"),
            vec![false, false, false, false, false, true, false]
        );
        let sb = vals.signbit().expect("signbit").to_bool_vec().expect("b");
        assert!(!sb[0]);
        assert!(sb[1]); // -0.0 has sign bit set
        assert!(!sb[2]);
        assert!(sb[3]);
        assert!(!sb[4]);
        assert!(sb[5]);

        // Complex sgn
        let z =
            Tensor::from_c64(&[(3.0, 4.0), (0.0, 0.0), (-2.0, 0.0)], &[3], Device::Cpu).expect("z");
        let sz = z.sgn().expect("sgn complex").to_c64_vec().expect("c64");
        assert!((sz[0].0 - 0.6).abs() < 1e-6 && (sz[0].1 - 0.8).abs() < 1e-6);
        assert_eq!(sz[1], (0.0, 0.0));
        assert!((sz[2].0 + 1.0).abs() < 1e-6 && sz[2].1.abs() < 1e-6);

        // logical_xor with broadcasting
        let la = Tensor::from_bool(&[true, false], &[2, 1], Device::Cpu).expect("la");
        let lb = Tensor::from_bool(&[true, false], &[1, 2], Device::Cpu).expect("lb");
        let lx = la.logical_xor(&lb).expect("logical_xor");
        assert_eq!(lx.dims(), &[2, 2]);
        assert_eq!(
            lx.to_bool_vec().expect("lx"),
            vec![false, true, true, false]
        );

        // isclose & allclose
        let a = Tensor::from_f32(&[1.0, f32::NAN, f32::INFINITY], &[3], Device::Cpu).expect("a");
        let b =
            Tensor::from_f32(&[1.0 + 1e-6, f32::NAN, f32::INFINITY], &[3], Device::Cpu).expect("b");
        assert_eq!(
            a.isclose(&b, 1e-5, 1e-8, false)
                .expect("isclose no nan")
                .to_bool_vec()
                .expect("b"),
            vec![true, false, true]
        );
        assert!(!a.allclose(&b, 1e-5, 1e-8, false).expect("allclose false"));
        assert!(a.allclose(&b, 1e-5, 1e-8, true).expect("allclose true"));

        // tensor_equal semantics: -0.0 == +0.0, NaN != NaN, shape mismatch -> false,
        // cross-dtype exact value equality (PyTorch 2.14.1 parity without i64/f64 precision loss)
        let z_pos = Tensor::from_f32(&[0.0, 1.0], &[2], Device::Cpu).expect("z_pos");
        let z_neg = Tensor::from_f32(&[-0.0, 1.0], &[2], Device::Cpu).expect("z_neg");
        assert!(z_pos.tensor_equal(&z_neg).expect("neg zero eq"));

        let nan_t = Tensor::from_f32(&[f32::NAN], &[1], Device::Cpu).expect("nan");
        assert!(!nan_t.tensor_equal(&nan_t).expect("nan ne nan"));

        let diff_shape = Tensor::from_f32(&[0.0, 1.0], &[1, 2], Device::Cpu).expect("diff_shape");
        assert!(!z_pos.tensor_equal(&diff_shape).expect("diff shape"));

        let diff_dtype = Tensor::from_f64(&[0.0, 1.0], &[2], Device::Cpu).expect("diff_dtype");
        assert!(z_pos.tensor_equal(&diff_dtype).expect("f32 eq f64"));

        // Cross-dtype I64 vs F64 precision preservation: 2^53 is exact, 2^53 + 1 is not
        let big_exact_i = Tensor::from_i64(&[1i64 << 53], &[1], Device::Cpu).expect("big_exact_i");
        let big_exact_f =
            Tensor::from_f64(&[(1i64 << 53) as f64], &[1], Device::Cpu).expect("big_exact_f");
        assert!(big_exact_i
            .tensor_equal(&big_exact_f)
            .expect("2^53 exact eq"));

        let big_inexact_i =
            Tensor::from_i64(&[(1i64 << 53) + 1], &[1], Device::Cpu).expect("big_inexact_i");
        let big_inexact_f = Tensor::from_f64(&[((1i64 << 53) + 1) as f64], &[1], Device::Cpu)
            .expect("big_inexact_f");
        assert!(!big_inexact_i
            .tensor_equal(&big_inexact_f)
            .expect("2^53+1 i64 ne rounded f64"));

        let i64_max_t = Tensor::from_i64(&[i64::MAX], &[1], Device::Cpu).expect("i64_max");
        let i64_max_f = Tensor::from_f64(&[i64::MAX as f64], &[1], Device::Cpu).expect("i64_max_f");
        assert!(!i64_max_t
            .tensor_equal(&i64_max_f)
            .expect("i64::MAX ne 2^63"));
        let i64_min_t = Tensor::from_i64(&[i64::MIN], &[1], Device::Cpu).expect("i64_min");
        let i64_min_f = Tensor::from_f64(&[i64::MIN as f64], &[1], Device::Cpu).expect("i64_min_f");
        assert!(i64_min_t
            .tensor_equal(&i64_min_f)
            .expect("i64::MIN eq -2^63"));

        // Bool vs Int / Float
        let b_t = Tensor::from_bool(&[false, true], &[2], Device::Cpu).expect("b_t");
        let i_t = Tensor::from_i64(&[0, 1], &[2], Device::Cpu).expect("i_t");
        assert!(b_t.tensor_equal(&i_t).expect("bool eq i64"));
        assert!(b_t.tensor_equal(&z_pos).expect("bool eq f32"));
        let i2_t = Tensor::from_i64(&[0, 2], &[2], Device::Cpu).expect("i2_t");
        assert!(!b_t.tensor_equal(&i2_t).expect("bool ne 2"));

        // Complex (re, 0.0) vs Real, non-zero imag -> false, NaN != NaN
        let c_real = Tensor::from_c64(&[(-0.0, 0.0), (1.0, -0.0)], &[2], Device::Cpu).expect("cr");
        assert!(c_real.tensor_equal(&z_pos).expect("c64(re,0) eq f32"));
        assert!(c_real.tensor_equal(&i_t).expect("c64(re,0) eq i64"));
        let c_imag = Tensor::from_c64(&[(0.0, 0.0), (1.0, 0.5)], &[2], Device::Cpu).expect("ci");
        assert!(!c_imag.tensor_equal(&z_pos).expect("c64(re,im!=0) ne f32"));
        let c_nan = Tensor::from_c128(&[(f64::NAN, 0.0)], &[1], Device::Cpu).expect("cnan");
        assert!(!c_nan
            .tensor_equal(&nan_t)
            .expect("complex nan ne float nan"));
        let c_big = Tensor::from_c128(&[(((1i64 << 53) + 1) as f64, 0.0)], &[1], Device::Cpu)
            .expect("c_big");
        assert!(!c_big
            .tensor_equal(&big_inexact_i)
            .expect("c128 ne i64 2^53+1"));

        // Empty same-shape tensors of differing dtypes are equal
        let e_f32 = Tensor::zeros(&[0, 2], DType::F32, Device::Cpu).expect("e_f32");
        let e_i64 = Tensor::zeros(&[0, 2], DType::I64, Device::Cpu).expect("e_i64");
        assert!(e_f32.tensor_equal(&e_i64).expect("empty diff dtype eq"));

        // Minor #1: sgn on Bool (returns clone) and Complex (±Inf, 0.0) -> (NaN, NaN)
        let sgn_b = b_t.sgn().expect("sgn bool");
        assert_eq!(sgn_b.dtype(), DType::Bool);
        assert_eq!(sgn_b.to_bool_vec().expect("sb"), vec![false, true]);
        assert_ne!(sgn_b.storage_id(), b_t.storage_id());

        let c_inf = Tensor::from_c128(
            &[
                (f64::INFINITY, 0.0),
                (f64::NEG_INFINITY, 0.0),
                (0.0, f64::INFINITY),
                (f64::INFINITY, 1.0),
                (f64::NAN, 0.0),
            ],
            &[5],
            Device::Cpu,
        )
        .expect("c_inf");
        let sgn_c_inf = c_inf
            .sgn()
            .expect("sgn complex inf")
            .to_c128_vec()
            .expect("c128");
        for &(re, im) in &sgn_c_inf {
            assert!(
                re.is_nan() && im.is_nan(),
                "expected (NaN, NaN), got ({re}, {im})"
            );
        }
    }
}
