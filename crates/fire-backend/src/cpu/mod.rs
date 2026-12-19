//! CPU compute kernels and safe typed-view helpers.

pub mod comp_tensor_ops;
pub mod conv_pool;
pub mod dropin_ops;
pub mod elementwise;
pub mod fft;
pub mod flex_sparse;
pub mod fp8_gemm;
pub mod fused;
pub mod grid_pool_adv;
pub mod linalg_complex;
pub mod linalg_decomp;
pub mod longtail_ops;
pub mod losses_act;
pub mod matmul;
pub mod quant_adv;
pub mod reduce;
pub mod scan_transform;
pub mod spatial_ext;
pub mod special_ops;
pub mod surface_ops;

use std::sync::Arc;

use fire_alloc::{CpuSlabPool, PooledCpuBuffer};
use fire_types::{DType, FireError, FireResult};

use crate::{StorageBuffer, TensorView};

/// Extracts the backing `PooledCpuBuffer` from a `TensorView` or returns `DeviceMismatch`.
#[inline]
pub(crate) fn require_cpu_buf<'a>(view: &TensorView<'a>) -> FireResult<&'a PooledCpuBuffer> {
    match view.buf {
        StorageBuffer::Cpu(buf) => Ok(buf),
        other => Err(FireError::DeviceMismatch(format!(
            "Expected CPU buffer, got {:?}",
            other.device()
        ))),
    }
}

/// Returns `true` iff `buf` has both a 4-byte-multiple byte length and a 4-byte-aligned base
/// pointer, making `buf.as_f32_slice()` / `buf.as_i32_slice()` safe without panicking on
/// externally owned unaligned buffers.
#[inline]
pub(crate) fn is_aligned_4(buf: &PooledCpuBuffer) -> bool {
    buf.len().is_multiple_of(4) && (buf.as_ptr() as usize).is_multiple_of(4)
}

/// Returns `Some(&[f32])` when `dtype == DType::F32` and `buf` satisfies [`is_aligned_4`],
/// otherwise `None` so callers fall back cleanly to byte-wise little-endian decoding.
#[inline]
pub(crate) fn try_as_f32_slice(buf: &PooledCpuBuffer, dtype: DType) -> Option<&[f32]> {
    (dtype == DType::F32 && is_aligned_4(buf)).then(|| buf.as_f32_slice())
}

/// Validates that `dtype` is a floating-point representation supported by float compute kernels.
#[inline]
pub(crate) fn ensure_float_dtype(dtype: DType, op_name: &str) -> FireResult<()> {
    if dtype.is_floating_point() {
        Ok(())
    } else {
        Err(FireError::DTypeMismatch(format!(
            "{op_name} requires a floating-point dtype, got {dtype}"
        )))
    }
}

/// Converts little-endian bytes into `Vec<f32>`, checking length is a multiple of 4.
pub(crate) fn bytes_to_f32_vec(bytes: &[u8]) -> FireResult<Vec<f32>> {
    if !bytes.len().is_multiple_of(4) {
        return Err(FireError::DTypeMismatch(format!(
            "Cannot reinterpret {} bytes as f32 (not a multiple of 4)",
            bytes.len()
        )));
    }
    let mut out = Vec::with_capacity(bytes.len() / 4);
    let (chunks, _) = bytes.as_chunks::<4>();
    for &chunk in chunks {
        out.push(f32::from_le_bytes(chunk));
    }
    Ok(out)
}

/// Converts little-endian bytes into `Vec<i32>`, checking length is a multiple of 4.
pub(crate) fn bytes_to_i32_vec(bytes: &[u8]) -> FireResult<Vec<i32>> {
    if !bytes.len().is_multiple_of(4) {
        return Err(FireError::DTypeMismatch(format!(
            "Cannot reinterpret {} bytes as i32 (not a multiple of 4)",
            bytes.len()
        )));
    }
    let mut out = Vec::with_capacity(bytes.len() / 4);
    let (chunks, _) = bytes.as_chunks::<4>();
    for &chunk in chunks {
        out.push(i32::from_le_bytes(chunk));
    }
    Ok(out)
}

/// Converts little-endian bytes into `Vec<i64>`, checking length is a multiple of 8.
pub(crate) fn bytes_to_i64_vec(bytes: &[u8]) -> FireResult<Vec<i64>> {
    if !bytes.len().is_multiple_of(8) {
        return Err(FireError::DTypeMismatch(format!(
            "Cannot reinterpret {} bytes as i64 (not a multiple of 8)",
            bytes.len()
        )));
    }
    let mut out = Vec::with_capacity(bytes.len() / 8);
    let (chunks, _) = bytes.as_chunks::<8>();
    for &chunk in chunks {
        out.push(i64::from_le_bytes(chunk));
    }
    Ok(out)
}

/// Converts little-endian bytes into `Vec<i16>`, checking length is a multiple of 2.
pub fn bytes_to_i16_vec(bytes: &[u8]) -> FireResult<Vec<i16>> {
    if !bytes.len().is_multiple_of(2) {
        return Err(FireError::DTypeMismatch(format!(
            "Cannot reinterpret {} bytes as i16 (not a multiple of 2)",
            bytes.len()
        )));
    }
    let mut out = Vec::with_capacity(bytes.len() / 2);
    let (chunks, _) = bytes.as_chunks::<2>();
    for &chunk in chunks {
        out.push(i16::from_le_bytes(chunk));
    }
    Ok(out)
}

/// Converts little-endian bytes into `Vec<u16>`, checking length is a multiple of 2.
pub fn bytes_to_u16_vec(bytes: &[u8]) -> FireResult<Vec<u16>> {
    if !bytes.len().is_multiple_of(2) {
        return Err(FireError::DTypeMismatch(format!(
            "Cannot reinterpret {} bytes as u16 (not a multiple of 2)",
            bytes.len()
        )));
    }
    let mut out = Vec::with_capacity(bytes.len() / 2);
    let (chunks, _) = bytes.as_chunks::<2>();
    for &chunk in chunks {
        out.push(u16::from_le_bytes(chunk));
    }
    Ok(out)
}

/// Converts little-endian bytes into `Vec<u32>`, checking length is a multiple of 4.
pub fn bytes_to_u32_vec(bytes: &[u8]) -> FireResult<Vec<u32>> {
    if !bytes.len().is_multiple_of(4) {
        return Err(FireError::DTypeMismatch(format!(
            "Cannot reinterpret {} bytes as u32 (not a multiple of 4)",
            bytes.len()
        )));
    }
    let mut out = Vec::with_capacity(bytes.len() / 4);
    let (chunks, _) = bytes.as_chunks::<4>();
    for &chunk in chunks {
        out.push(u32::from_le_bytes(chunk));
    }
    Ok(out)
}

/// Converts little-endian bytes into `Vec<u64>`, checking length is a multiple of 8.
pub fn bytes_to_u64_vec(bytes: &[u8]) -> FireResult<Vec<u64>> {
    if !bytes.len().is_multiple_of(8) {
        return Err(FireError::DTypeMismatch(format!(
            "Cannot reinterpret {} bytes as u64 (not a multiple of 8)",
            bytes.len()
        )));
    }
    let mut out = Vec::with_capacity(bytes.len() / 8);
    let (chunks, _) = bytes.as_chunks::<8>();
    for &chunk in chunks {
        out.push(u64::from_le_bytes(chunk));
    }
    Ok(out)
}

/// Converts little-endian bytes into `Vec<f64>`, checking length is a multiple of 8.
pub(crate) fn bytes_to_f64_vec(bytes: &[u8]) -> FireResult<Vec<f64>> {
    if !bytes.len().is_multiple_of(8) {
        return Err(FireError::DTypeMismatch(format!(
            "Cannot reinterpret {} bytes as f64 (not a multiple of 8)",
            bytes.len()
        )));
    }
    let mut out = Vec::with_capacity(bytes.len() / 8);
    let (chunks, _) = bytes.as_chunks::<8>();
    for &chunk in chunks {
        out.push(f64::from_le_bytes(chunk));
    }
    Ok(out)
}

/// Reads a single floating-point scalar at element index `elem_idx` as `f32`.
#[inline]
pub(crate) fn read_float_at(bytes: &[u8], dtype: DType, elem_idx: usize) -> FireResult<f32> {
    let stride = dtype.byte_size();
    let start = elem_idx.checked_mul(stride).ok_or_else(|| {
        FireError::OutOfBounds(format!("Element index {elem_idx} overflows byte offset"))
    })?;
    let end = start.checked_add(stride).ok_or_else(|| {
        FireError::OutOfBounds(format!("Element index {elem_idx} overflows byte end"))
    })?;
    if end > bytes.len() {
        return Err(FireError::OutOfBounds(format!(
            "Element index {elem_idx} (bytes {start}..{end}) out of bounds for buffer of {} bytes",
            bytes.len()
        )));
    }
    match dtype {
        DType::F64 => Ok(f64::from_le_bytes([
            bytes[start],
            bytes[start + 1],
            bytes[start + 2],
            bytes[start + 3],
            bytes[start + 4],
            bytes[start + 5],
            bytes[start + 6],
            bytes[start + 7],
        ]) as f32),
        DType::F32 => Ok(f32::from_le_bytes([
            bytes[start],
            bytes[start + 1],
            bytes[start + 2],
            bytes[start + 3],
        ])),
        DType::F16 => Ok(DType::f16_bits_to_f32(u16::from_le_bytes([
            bytes[start],
            bytes[start + 1],
        ]))),
        DType::BF16 => Ok(DType::bf16_bits_to_f32(u16::from_le_bytes([
            bytes[start],
            bytes[start + 1],
        ]))),
        DType::F8E4M3Fn => Ok(DType::f8e4m3fn_bits_to_f32(bytes[start])),
        DType::F8E5M2 => Ok(DType::f8e5m2_bits_to_f32(bytes[start])),
        _ => Err(FireError::DTypeMismatch(format!(
            "Expected floating-point dtype, got {dtype}"
        ))),
    }
}

/// Writes a single floating-point scalar `val` at element index `elem_idx` in target `dtype`.
#[inline]
pub(crate) fn write_float_at(
    bytes: &mut [u8],
    dtype: DType,
    elem_idx: usize,
    val: f32,
) -> FireResult<()> {
    let stride = dtype.byte_size();
    let start = elem_idx.checked_mul(stride).ok_or_else(|| {
        FireError::OutOfBounds(format!("Output index {elem_idx} overflows byte offset"))
    })?;
    let end = start.checked_add(stride).ok_or_else(|| {
        FireError::OutOfBounds(format!("Output index {elem_idx} overflows byte end"))
    })?;
    if end > bytes.len() {
        return Err(FireError::OutOfBounds(format!(
            "Output index {elem_idx} out of bounds for buffer of {} bytes",
            bytes.len()
        )));
    }
    match dtype {
        DType::F64 => {
            bytes[start..end].copy_from_slice(&f64::from(val).to_le_bytes());
            Ok(())
        }
        DType::F32 => {
            bytes[start..end].copy_from_slice(&val.to_le_bytes());
            Ok(())
        }
        DType::F16 => {
            bytes[start..end].copy_from_slice(&DType::f32_to_f16_bits(val).to_le_bytes());
            Ok(())
        }
        DType::BF16 => {
            bytes[start..end].copy_from_slice(&DType::f32_to_bf16_bits(val).to_le_bytes());
            Ok(())
        }
        DType::F8E4M3Fn => {
            bytes[start] = DType::f32_to_f8e4m3fn_bits(val);
            Ok(())
        }
        DType::F8E5M2 => {
            bytes[start] = DType::f32_to_f8e5m2_bits(val);
            Ok(())
        }
        _ => Err(FireError::DTypeMismatch(format!(
            "Expected floating-point dtype, got {dtype}"
        ))),
    }
}

/// Reads a single floating-point scalar at element index `elem_idx` as `f64`,
/// preserving full 53-bit precision for `DType::F64`.
#[inline]
pub(crate) fn read_f64_at(bytes: &[u8], dtype: DType, elem_idx: usize) -> FireResult<f64> {
    let stride = dtype.byte_size();
    let start = elem_idx.checked_mul(stride).ok_or_else(|| {
        FireError::OutOfBounds(format!("Element index {elem_idx} overflows byte offset"))
    })?;
    let end = start.checked_add(stride).ok_or_else(|| {
        FireError::OutOfBounds(format!("Element index {elem_idx} overflows byte end"))
    })?;
    if end > bytes.len() {
        return Err(FireError::OutOfBounds(format!(
            "Element index {elem_idx} (bytes {start}..{end}) out of bounds for buffer of {} bytes",
            bytes.len()
        )));
    }
    match dtype {
        DType::F64 => Ok(f64::from_le_bytes([
            bytes[start],
            bytes[start + 1],
            bytes[start + 2],
            bytes[start + 3],
            bytes[start + 4],
            bytes[start + 5],
            bytes[start + 6],
            bytes[start + 7],
        ])),
        DType::F32 => Ok(f64::from(f32::from_le_bytes([
            bytes[start],
            bytes[start + 1],
            bytes[start + 2],
            bytes[start + 3],
        ]))),
        DType::F16 => Ok(f64::from(DType::f16_bits_to_f32(u16::from_le_bytes([
            bytes[start],
            bytes[start + 1],
        ])))),
        DType::BF16 => Ok(f64::from(DType::bf16_bits_to_f32(u16::from_le_bytes([
            bytes[start],
            bytes[start + 1],
        ])))),
        DType::F8E4M3Fn => Ok(f64::from(DType::f8e4m3fn_bits_to_f32(bytes[start]))),
        DType::F8E5M2 => Ok(f64::from(DType::f8e5m2_bits_to_f32(bytes[start]))),
        _ => Err(FireError::DTypeMismatch(format!(
            "Expected floating-point dtype, got {dtype}"
        ))),
    }
}

/// Writes a single floating-point scalar `val` at element index `elem_idx` in target `dtype`,
/// preserving exact 64-bit precision for `DType::F64`.
#[inline]
pub(crate) fn write_f64_at(
    bytes: &mut [u8],
    dtype: DType,
    elem_idx: usize,
    val: f64,
) -> FireResult<()> {
    let stride = dtype.byte_size();
    let start = elem_idx.checked_mul(stride).ok_or_else(|| {
        FireError::OutOfBounds(format!("Output index {elem_idx} overflows byte offset"))
    })?;
    let end = start.checked_add(stride).ok_or_else(|| {
        FireError::OutOfBounds(format!("Output index {elem_idx} overflows byte end"))
    })?;
    if end > bytes.len() {
        return Err(FireError::OutOfBounds(format!(
            "Output index {elem_idx} out of bounds for buffer of {} bytes",
            bytes.len()
        )));
    }
    match dtype {
        DType::F64 => {
            bytes[start..end].copy_from_slice(&val.to_le_bytes());
            Ok(())
        }
        DType::F32 => {
            bytes[start..end].copy_from_slice(&(val as f32).to_le_bytes());
            Ok(())
        }
        DType::F16 => {
            bytes[start..end].copy_from_slice(&DType::f32_to_f16_bits(val as f32).to_le_bytes());
            Ok(())
        }
        DType::BF16 => {
            bytes[start..end].copy_from_slice(&DType::f32_to_bf16_bits(val as f32).to_le_bytes());
            Ok(())
        }
        DType::F8E4M3Fn => {
            bytes[start] = DType::f32_to_f8e4m3fn_bits(val as f32);
            Ok(())
        }
        DType::F8E5M2 => {
            bytes[start] = DType::f32_to_f8e5m2_bits(val as f32);
            Ok(())
        }
        _ => Err(FireError::DTypeMismatch(format!(
            "Expected floating-point dtype, got {dtype}"
        ))),
    }
}

/// Reads an `i32` scalar at element index `elem_idx` with bounds checking.
#[inline]
pub(crate) fn read_i32_at(bytes: &[u8], elem_idx: usize) -> FireResult<i32> {
    let start = elem_idx.checked_mul(4).ok_or_else(|| {
        FireError::OutOfBounds(format!("i32 index {elem_idx} overflows byte offset"))
    })?;
    let end = start.checked_add(4).ok_or_else(|| {
        FireError::OutOfBounds(format!("i32 index {elem_idx} overflows byte end"))
    })?;
    if end > bytes.len() {
        return Err(FireError::OutOfBounds(format!(
            "i32 element index {elem_idx} out of bounds for buffer of {} bytes",
            bytes.len()
        )));
    }
    Ok(i32::from_le_bytes([
        bytes[start],
        bytes[start + 1],
        bytes[start + 2],
        bytes[start + 3],
    ]))
}

/// Allocates a contiguous `PooledCpuBuffer` of `dtype` populated from `f32` values.
pub(crate) fn f32_slice_to_cpu_buf(
    pool: &Arc<CpuSlabPool>,
    dtype: DType,
    vals: &[f32],
) -> FireResult<PooledCpuBuffer> {
    let mut out = pool.alloc_zeroed(vals.len() * dtype.byte_size())?;
    if dtype == DType::F32 {
        out.as_f32_mut_slice().copy_from_slice(vals);
        return Ok(out);
    }
    let out_bytes = out.as_mut_slice();
    for (idx, &v) in vals.iter().enumerate() {
        write_float_at(out_bytes, dtype, idx, v)?;
    }
    Ok(out)
}

/// Copies any strided/offset/broadcast CPU `TensorView` into a dense C-contiguous `PooledCpuBuffer`.
pub(crate) fn materialize_contiguous(
    pool: &Arc<CpuSlabPool>,
    view: TensorView<'_>,
) -> FireResult<PooledCpuBuffer> {
    let src_buf = require_cpu_buf(&view)?;
    let src = src_buf.as_slice();
    let elem_size = view.dtype.byte_size();
    let numel = view.shape.numel();
    let out_bytes = numel.checked_mul(elem_size).ok_or_else(|| {
        FireError::OutOfBounds("Output byte size overflow in materialize_contiguous".into())
    })?;

    if numel == 0 {
        return pool.alloc_zeroed(0);
    }

    if view.is_contiguous() {
        let start = view.offset.checked_mul(elem_size).ok_or_else(|| {
            FireError::OutOfBounds("Storage offset overflow in materialize_contiguous".into())
        })?;
        let end = start.checked_add(out_bytes).ok_or_else(|| {
            FireError::OutOfBounds("Slice end overflow in materialize_contiguous".into())
        })?;
        if end > src.len() {
            return Err(FireError::OutOfBounds(format!(
                "Contiguous view byte range {start}..{end} exceeds storage length {}",
                src.len()
            )));
        }
        return pool.alloc_from_bytes(&src[start..end]);
    }

    let mut out = pool.alloc_zeroed(out_bytes)?;
    let dst = out.as_mut_slice();
    for flat in 0..numel {
        let src_elem = view.strides.offset_for_flat(view.shape, view.offset, flat);
        let s_start = src_elem.checked_mul(elem_size).ok_or_else(|| {
            FireError::OutOfBounds("Strided offset overflow in materialize_contiguous".into())
        })?;
        let s_end = s_start.checked_add(elem_size).ok_or_else(|| {
            FireError::OutOfBounds("Strided end overflow in materialize_contiguous".into())
        })?;
        if s_end > src.len() {
            return Err(FireError::OutOfBounds(format!(
                "Strided element {src_elem} exceeds storage length {} bytes",
                src.len()
            )));
        }
        let d_start = flat * elem_size;
        dst[d_start..d_start + elem_size].copy_from_slice(&src[s_start..s_end]);
    }
    Ok(out)
}
