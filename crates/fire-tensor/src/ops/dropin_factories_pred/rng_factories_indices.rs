//! Global RNG state tensor accessors, random/diagonal/logspace factories, and
//! triangular/unravel matrix-index helpers.

use std::sync::Arc;

use fire_backend::StorageBuffer;
use fire_types::{DType, Device, FireError, FireResult, Generator, Shape};

use crate::autograd::{is_grad_enabled, no_grad, GradNode, SavedSlot};
use crate::ops::compare::decode_bytes_to_i64;
use crate::tensor::factories::{encode_scalar, encode_scalar_i64};
use crate::tensor::{checked_byte_len, Tensor};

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
}
