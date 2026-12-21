#![forbid(unsafe_code)]
//! CPU kernels for complex inverse hyperbolic math, numerically stable reductions
//! (`logsumexp`, `amax`/`amin` + tie-splitting backward, `prod` + prefix-suffix backward,
//! `count_nonzero`), fused multiply/divide-add (`addcmul`, `addcdiv`), vector `cross`, and
//! `fill_diagonal`.
//!
//! All scalar computations run in IEEE-754 double precision (`f64`), 64-bit wrapping integers
//! (`i64`), or double-precision complex arithmetic (`C128`), with zero `unsafe` code and zero
//! panics in production paths.

mod math_cross_diag;
mod reduce_lse_prod;
#[cfg(test)]
mod tests;

pub use math_cross_diag::{
    run_addcdiv, run_addcmul, run_complex_inv_hyperbolic, run_cross, run_fill_diagonal,
};
pub use reduce_lse_prod::{
    run_amax, run_amax_amin_backward, run_amin, run_count_nonzero, run_logsumexp, run_prod,
    run_prod_backward,
};

use fire_types::{DType, FireError, FireResult, Shape, Strides};

use crate::TensorView;

use math_cross_diag::C128;

#[inline]
fn checked_out_bytes(numel: usize, dtype: DType, op: &str) -> FireResult<usize> {
    numel
        .checked_mul(dtype.byte_size())
        .ok_or_else(|| FireError::OutOfBounds(format!("{op}: output byte size overflow")))
}

#[inline]
fn checked_elem_range(
    elem_idx: usize,
    elem_size: usize,
    buf_len: usize,
    op: &str,
) -> FireResult<(usize, usize)> {
    let start = elem_idx.checked_mul(elem_size).ok_or_else(|| {
        FireError::OutOfBounds(format!("{op}: element index {elem_idx} overflow"))
    })?;
    let end = start
        .checked_add(elem_size)
        .ok_or_else(|| FireError::OutOfBounds(format!("{op}: element end {elem_idx} overflow")))?;
    if end > buf_len {
        return Err(FireError::OutOfBounds(format!(
            "{op}: element index {elem_idx} (bytes {start}..{end}) out of bounds for {buf_len} bytes"
        )));
    }
    Ok((start, end))
}

#[inline]
fn checked_axis_offset(base: usize, k: usize, axis_stride: usize, op: &str) -> FireResult<usize> {
    let delta = k.checked_mul(axis_stride).ok_or_else(|| {
        FireError::OutOfBounds(format!(
            "{op}: axis step {k} * stride {axis_stride} overflow"
        ))
    })?;
    base.checked_add(delta)
        .ok_or_else(|| FireError::OutOfBounds(format!("{op}: axis offset overflow")))
}

#[inline]
fn view_elem_offset(view: &TensorView<'_>, flat: usize, op: &str) -> FireResult<usize> {
    if view.is_contiguous() {
        return view
            .offset
            .checked_add(flat)
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: element offset overflow")));
    }
    let dims = view.shape.dims();
    let strides = view.strides.as_slice();
    if strides.len() != dims.len() {
        return Err(FireError::InvalidArgument(format!(
            "{op}: strides rank {} does not match shape {} rank {}",
            strides.len(),
            view.shape,
            dims.len()
        )));
    }
    let mut rem = flat;
    let mut pos = view.offset;
    for d in (0..dims.len()).rev() {
        let sz = dims[d];
        if sz > 0 {
            let coord = rem % sz;
            rem /= sz;
            let delta = coord
                .checked_mul(strides[d])
                .ok_or_else(|| FireError::OutOfBounds(format!("{op}: stride offset overflow")))?;
            pos = pos
                .checked_add(delta)
                .ok_or_else(|| FireError::OutOfBounds(format!("{op}: element offset overflow")))?;
        }
    }
    Ok(pos)
}

#[inline]
fn slice_base_offset(
    shape: &Shape,
    strides: &Strides,
    storage_offset: usize,
    dim: usize,
    mut o: usize,
    mut i: usize,
    op: &str,
) -> FireResult<usize> {
    let dims = shape.dims();
    let s = strides.as_slice();
    if s.len() != dims.len() || dim >= dims.len() {
        return Err(FireError::InvalidArgument(format!(
            "{op}: invalid dimension {dim} or strides rank {} for shape {shape}",
            s.len()
        )));
    }
    let mut pos = storage_offset;
    for d in (0..dim).rev() {
        let sz = dims[d];
        if sz > 0 {
            let coord = o % sz;
            o /= sz;
            let delta = coord
                .checked_mul(s[d])
                .ok_or_else(|| FireError::OutOfBounds(format!("{op}: outer stride overflow")))?;
            pos = pos
                .checked_add(delta)
                .ok_or_else(|| FireError::OutOfBounds(format!("{op}: outer offset overflow")))?;
        }
    }
    for d in (dim + 1..dims.len()).rev() {
        let sz = dims[d];
        if sz > 0 {
            let coord = i % sz;
            i /= sz;
            let delta = coord
                .checked_mul(s[d])
                .ok_or_else(|| FireError::OutOfBounds(format!("{op}: inner stride overflow")))?;
            pos = pos
                .checked_add(delta)
                .ok_or_else(|| FireError::OutOfBounds(format!("{op}: inner offset overflow")))?;
        }
    }
    Ok(pos)
}

#[inline]
fn validate_view_strides(view: &TensorView<'_>, op: &str) -> FireResult<()> {
    if view.strides.as_slice().len() != view.shape.rank() {
        return Err(FireError::InvalidArgument(format!(
            "{op}: strides rank {} does not match shape {} rank {}",
            view.strides.as_slice().len(),
            view.shape,
            view.shape.rank()
        )));
    }
    Ok(())
}

#[inline]
fn read_i128_at(bytes: &[u8], dtype: DType, elem_idx: usize, op: &str) -> FireResult<i128> {
    let (s, _) = checked_elem_range(elem_idx, dtype.byte_size(), bytes.len(), op)?;
    match dtype {
        DType::I64 => Ok(i128::from(i64::from_le_bytes([
            bytes[s],
            bytes[s + 1],
            bytes[s + 2],
            bytes[s + 3],
            bytes[s + 4],
            bytes[s + 5],
            bytes[s + 6],
            bytes[s + 7],
        ]))),
        DType::U64 => Ok(i128::from(u64::from_le_bytes([
            bytes[s],
            bytes[s + 1],
            bytes[s + 2],
            bytes[s + 3],
            bytes[s + 4],
            bytes[s + 5],
            bytes[s + 6],
            bytes[s + 7],
        ]))),
        DType::I32 => Ok(i128::from(i32::from_le_bytes([
            bytes[s],
            bytes[s + 1],
            bytes[s + 2],
            bytes[s + 3],
        ]))),
        DType::U32 => Ok(i128::from(u32::from_le_bytes([
            bytes[s],
            bytes[s + 1],
            bytes[s + 2],
            bytes[s + 3],
        ]))),
        DType::I16 => Ok(i128::from(i16::from_le_bytes([bytes[s], bytes[s + 1]]))),
        DType::U16 => Ok(i128::from(u16::from_le_bytes([bytes[s], bytes[s + 1]]))),
        DType::I8 => Ok(i128::from(bytes[s] as i8)),
        DType::U8 => Ok(i128::from(bytes[s])),
        DType::Bool => Ok(i128::from(bytes[s] != 0)),
        _ => Err(FireError::DTypeMismatch(format!(
            "{op}: expected integer or Bool dtype, got {dtype}"
        ))),
    }
}

#[inline]
fn write_i128_at(
    bytes: &mut [u8],
    dtype: DType,
    elem_idx: usize,
    val: i128,
    op: &str,
) -> FireResult<()> {
    let (s, e) = checked_elem_range(elem_idx, dtype.byte_size(), bytes.len(), op)?;
    match dtype {
        DType::I64 => bytes[s..e].copy_from_slice(&(val as i64).to_le_bytes()),
        DType::U64 => bytes[s..e].copy_from_slice(&(val as u64).to_le_bytes()),
        DType::I32 => bytes[s..e].copy_from_slice(&(val as i32).to_le_bytes()),
        DType::U32 => bytes[s..e].copy_from_slice(&(val as u32).to_le_bytes()),
        DType::I16 => bytes[s..e].copy_from_slice(&(val as i16).to_le_bytes()),
        DType::U16 => bytes[s..e].copy_from_slice(&(val as u16).to_le_bytes()),
        DType::I8 => bytes[s] = (val as i8) as u8,
        DType::U8 => bytes[s] = val as u8,
        DType::Bool => bytes[s] = u8::from(val != 0),
        _ => {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: expected integer or Bool dtype, got {dtype}"
            )));
        }
    }
    Ok(())
}

#[inline]
fn read_complex_at(bytes: &[u8], dtype: DType, elem_idx: usize, op: &str) -> FireResult<C128> {
    let (s, _) = checked_elem_range(elem_idx, dtype.byte_size(), bytes.len(), op)?;
    match dtype {
        DType::Complex64 => {
            let re = f32::from_le_bytes([bytes[s], bytes[s + 1], bytes[s + 2], bytes[s + 3]]);
            let im = f32::from_le_bytes([bytes[s + 4], bytes[s + 5], bytes[s + 6], bytes[s + 7]]);
            Ok(C128::new(f64::from(re), f64::from(im)))
        }
        DType::Complex128 => {
            let re = f64::from_le_bytes([
                bytes[s],
                bytes[s + 1],
                bytes[s + 2],
                bytes[s + 3],
                bytes[s + 4],
                bytes[s + 5],
                bytes[s + 6],
                bytes[s + 7],
            ]);
            let im = f64::from_le_bytes([
                bytes[s + 8],
                bytes[s + 9],
                bytes[s + 10],
                bytes[s + 11],
                bytes[s + 12],
                bytes[s + 13],
                bytes[s + 14],
                bytes[s + 15],
            ]);
            Ok(C128::new(re, im))
        }
        _ => Err(FireError::DTypeMismatch(format!(
            "{op}: expected Complex64 or Complex128 dtype, got {dtype}"
        ))),
    }
}

#[inline]
fn write_complex_at(
    bytes: &mut [u8],
    dtype: DType,
    elem_idx: usize,
    val: C128,
    op: &str,
) -> FireResult<()> {
    let (s, _) = checked_elem_range(elem_idx, dtype.byte_size(), bytes.len(), op)?;
    match dtype {
        DType::Complex64 => {
            bytes[s..s + 4].copy_from_slice(&(val.re as f32).to_le_bytes());
            bytes[s + 4..s + 8].copy_from_slice(&(val.im as f32).to_le_bytes());
            Ok(())
        }
        DType::Complex128 => {
            bytes[s..s + 8].copy_from_slice(&val.re.to_le_bytes());
            bytes[s + 8..s + 16].copy_from_slice(&val.im.to_le_bytes());
            Ok(())
        }
        _ => Err(FireError::DTypeMismatch(format!(
            "{op}: expected Complex64 or Complex128 dtype, got {dtype}"
        ))),
    }
}
