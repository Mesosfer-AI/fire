#![forbid(unsafe_code)]
//! Pure-Rust batched complex linear algebra and general non-symmetric eigensolver kernels
//! (`matmul`, `eig`/`eigvals`, `cholesky`, `lu_factor`, `lu`, `lu_solve`, `solve`,
//! `solve_triangular`, `inv`, `inv_ex`, `det`, `slogdet`, `qr`, `eigh`, `svd`, `lstsq`).
//!
//! All internal numerical computations run in full IEEE-754 double-precision complex arithmetic
//! (`C64 = (f64, f64)`), then encode outputs into `Complex64`/`Complex128` (and matching real
//! `F32`/`F64` or integer `I32`/`I64` dtypes where defined by PyTorch/LAPACK).

mod factor_solve;
mod spectral_svd;
#[cfg(test)]
mod tests;

use fire_alloc::PooledCpuBuffer;
use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::cpu::{read_f64_at, read_i32_at, require_cpu_buf, write_f64_at};
use crate::dispatch_cuda_rocm::{ensure_discrete_gpu_ready, upload_to_discrete_gpu};
use crate::{
    cpu_pool, host_copy_buffer, rebind_view, record_cpu_op, record_fallback_op, record_meta_op,
    unsupported_device_err, StorageBuffer, TensorView,
};

use factor_solve::C64;
pub use factor_solve::{
    run_complex_cholesky, run_complex_det, run_complex_inv, run_complex_inv_ex, run_complex_lu,
    run_complex_lu_factor, run_complex_lu_solve, run_complex_matmul, run_complex_qr,
    run_complex_slogdet, run_complex_solve, run_complex_solve_triangular,
};
pub use spectral_svd::{run_complex_eigh, run_complex_lstsq, run_complex_svd, run_eig};

// Shared validation, shape, and buffer conversion helpers

#[inline]
fn ensure_complex_dtype(dtype: DType, op: &str) -> FireResult<()> {
    if matches!(dtype, DType::Complex64 | DType::Complex128) {
        Ok(())
    } else {
        Err(FireError::DTypeMismatch(format!(
            "{op}: requires Complex64 or Complex128 dtype, got {dtype}"
        )))
    }
}

#[inline]
fn eig_output_dtype(dtype: DType, op: &str) -> FireResult<DType> {
    match dtype {
        DType::F32 | DType::Complex64 => Ok(DType::Complex64),
        DType::F64 | DType::Complex128 => Ok(DType::Complex128),
        other => Err(FireError::DTypeMismatch(format!(
            "{op}: requires F32, F64, Complex64, or Complex128 dtype, got {other}"
        ))),
    }
}

#[inline]
fn checked_byte_len(numel: usize, dtype: DType, op: &str) -> FireResult<usize> {
    numel.checked_mul(dtype.byte_size()).ok_or_else(|| {
        FireError::InvalidArgument(format!(
            "{op}: byte size overflow for {numel} elements of {dtype}"
        ))
    })
}

fn require_matrix_shape<'a>(shape: &'a Shape, op: &str) -> FireResult<(&'a [usize], usize, usize)> {
    let dims = shape.dims();
    if dims.len() < 2 {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: expected a tensor with at least 2 dimensions, got shape {shape}"
        )));
    }
    let r = dims.len();
    Ok((&dims[..r - 2], dims[r - 2], dims[r - 1]))
}

fn require_square_shape<'a>(shape: &'a Shape, op: &str) -> FireResult<(&'a [usize], usize)> {
    let (batch, m, n) = require_matrix_shape(shape, op)?;
    if m != n {
        return Err(FireError::InvalidArgument(format!(
            "{op}: expected square matrices (M == N), got shape {shape}"
        )));
    }
    Ok((batch, m))
}

fn checked_product(dims: &[usize], op: &str) -> FireResult<usize> {
    dims.iter().try_fold(1usize, |acc, &d| {
        acc.checked_mul(d).ok_or_else(|| {
            FireError::InvalidArgument(format!("{op}: dimension product overflow for {dims:?}"))
        })
    })
}

fn shape_with_tail(batch: &[usize], tail: &[usize]) -> FireResult<Shape> {
    let mut dims = Vec::with_capacity(batch.len() + tail.len());
    dims.extend_from_slice(batch);
    dims.extend_from_slice(tail);
    Shape::try_new(&dims)
}

#[inline]
fn read_complex_at(bytes: &[u8], dtype: DType, elem_idx: usize) -> FireResult<C64> {
    let stride = dtype.byte_size();
    let start = elem_idx.checked_mul(stride).ok_or_else(|| {
        FireError::OutOfBounds(format!("Complex element index {elem_idx} overflows offset"))
    })?;
    let end = start.checked_add(stride).ok_or_else(|| {
        FireError::OutOfBounds(format!("Complex element index {elem_idx} overflows end"))
    })?;
    if end > bytes.len() {
        return Err(FireError::OutOfBounds(format!(
            "Complex element index {elem_idx} ({start}..{end}) exceeds buffer of {} bytes",
            bytes.len()
        )));
    }
    match dtype {
        DType::Complex64 => {
            let re = f32::from_le_bytes([
                bytes[start],
                bytes[start + 1],
                bytes[start + 2],
                bytes[start + 3],
            ]);
            let im = f32::from_le_bytes([
                bytes[start + 4],
                bytes[start + 5],
                bytes[start + 6],
                bytes[start + 7],
            ]);
            Ok(C64::new(f64::from(re), f64::from(im)))
        }
        DType::Complex128 => {
            let re = f64::from_le_bytes([
                bytes[start],
                bytes[start + 1],
                bytes[start + 2],
                bytes[start + 3],
                bytes[start + 4],
                bytes[start + 5],
                bytes[start + 6],
                bytes[start + 7],
            ]);
            let im = f64::from_le_bytes([
                bytes[start + 8],
                bytes[start + 9],
                bytes[start + 10],
                bytes[start + 11],
                bytes[start + 12],
                bytes[start + 13],
                bytes[start + 14],
                bytes[start + 15],
            ]);
            Ok(C64::new(re, im))
        }
        DType::F32 | DType::F64 => Ok(C64::from_re(read_f64_at(bytes, dtype, elem_idx)?)),
        other => Err(FireError::DTypeMismatch(format!(
            "Expected complex or F32/F64 dtype, got {other}"
        ))),
    }
}

fn read_cpu_view_c64(view: TensorView<'_>, op: &str) -> FireResult<Vec<C64>> {
    let buf = require_cpu_buf(&view)?;
    let bytes = buf.as_slice();
    let numel = view.shape.checked_numel()?;
    let mut out = Vec::with_capacity(numel);
    if numel == 0 {
        return Ok(out);
    }
    if view.is_contiguous() {
        for i in 0..numel {
            let elem = view
                .offset
                .checked_add(i)
                .ok_or_else(|| FireError::OutOfBounds(format!("{op}: storage offset overflow")))?;
            out.push(read_complex_at(bytes, view.dtype, elem)?);
        }
    } else {
        for flat in 0..numel {
            let elem = view.strides.offset_for_flat(view.shape, view.offset, flat);
            out.push(read_complex_at(bytes, view.dtype, elem)?);
        }
    }
    Ok(out)
}

#[inline]
fn ensure_compute_device_ready(device: Device) -> FireResult<()> {
    match device {
        Device::Cpu | Device::Igpu | Device::Meta => Ok(()),
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => ensure_discrete_gpu_ready(dev),
    }
}

#[inline]
fn upload_cpu_buf_to_device(device: Device, cpu_buf: PooledCpuBuffer) -> FireResult<StorageBuffer> {
    match device {
        Device::Cpu => Ok(StorageBuffer::Cpu(cpu_buf)),
        Device::Igpu => StorageBuffer::from_bytes(Device::Igpu, cpu_buf.as_slice()),
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            upload_to_discrete_gpu(dev, cpu_buf.as_slice())
        }
        dev => Err(unsupported_device_err(dev)),
    }
}

fn read_any_view_c64(view: TensorView<'_>, op: &str) -> FireResult<Vec<C64>> {
    match view.device() {
        Device::Cpu => read_cpu_view_c64(view, op),
        Device::Igpu => {
            let host = host_copy_buffer(view)?;
            read_cpu_view_c64(rebind_view(view, &host), op)
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            ensure_discrete_gpu_ready(dev)?;
            let host = host_copy_buffer(view)?;
            read_cpu_view_c64(rebind_view(view, &host), op)
        }
        dev => Err(unsupported_device_err(dev)),
    }
}

fn read_cpu_view_i32(view: TensorView<'_>, op: &str) -> FireResult<Vec<i32>> {
    let buf = require_cpu_buf(&view)?;
    let bytes = buf.as_slice();
    let numel = view.shape.checked_numel()?;
    let mut out = Vec::with_capacity(numel);
    if numel == 0 {
        return Ok(out);
    }
    if view.is_contiguous() {
        for i in 0..numel {
            let elem = view
                .offset
                .checked_add(i)
                .ok_or_else(|| FireError::OutOfBounds(format!("{op}: storage offset overflow")))?;
            out.push(read_i32_at(bytes, elem)?);
        }
    } else {
        for flat in 0..numel {
            let elem = view.strides.offset_for_flat(view.shape, view.offset, flat);
            out.push(read_i32_at(bytes, elem)?);
        }
    }
    Ok(out)
}

fn read_any_view_i32(view: TensorView<'_>, op: &str) -> FireResult<Vec<i32>> {
    match view.device() {
        Device::Cpu => read_cpu_view_i32(view, op),
        Device::Igpu => {
            let host = host_copy_buffer(view)?;
            read_cpu_view_i32(rebind_view(view, &host), op)
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            ensure_discrete_gpu_ready(dev)?;
            let host = host_copy_buffer(view)?;
            read_cpu_view_i32(rebind_view(view, &host), op)
        }
        dev => Err(unsupported_device_err(dev)),
    }
}

fn encode_c64_cpu_buf(dtype: DType, vals: &[C64], op: &str) -> FireResult<PooledCpuBuffer> {
    let byte_len = checked_byte_len(vals.len(), dtype, op)?;
    let mut out = cpu_pool().alloc_zeroed(byte_len)?;
    if vals.is_empty() {
        return Ok(out);
    }
    let dst = out.as_mut_slice();
    match dtype {
        DType::Complex64 => {
            for (idx, &z) in vals.iter().enumerate() {
                let off = idx * 8;
                dst[off..off + 4].copy_from_slice(&(z.re as f32).to_le_bytes());
                dst[off + 4..off + 8].copy_from_slice(&(z.im as f32).to_le_bytes());
            }
        }
        DType::Complex128 => {
            for (idx, &z) in vals.iter().enumerate() {
                let off = idx * 16;
                dst[off..off + 8].copy_from_slice(&z.re.to_le_bytes());
                dst[off + 8..off + 16].copy_from_slice(&z.im.to_le_bytes());
            }
        }
        other => {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: expected complex output dtype, got {other}"
            )));
        }
    }
    Ok(out)
}

fn encode_c64_to_device(
    device: Device,
    dtype: DType,
    vals: &[C64],
    op: &str,
) -> FireResult<StorageBuffer> {
    let cpu_buf = encode_c64_cpu_buf(dtype, vals, op)?;
    upload_cpu_buf_to_device(device, cpu_buf)
}

fn encode_f64_to_device(
    device: Device,
    dtype: DType,
    vals: &[f64],
    op: &str,
) -> FireResult<StorageBuffer> {
    let byte_len = checked_byte_len(vals.len(), dtype, op)?;
    let mut cpu_buf = cpu_pool().alloc_zeroed(byte_len)?;
    if !vals.is_empty() {
        let dst = cpu_buf.as_mut_slice();
        match dtype {
            DType::F64 => {
                for (idx, &v) in vals.iter().enumerate() {
                    let off = idx * 8;
                    dst[off..off + 8].copy_from_slice(&v.to_le_bytes());
                }
            }
            DType::F32 => {
                for (idx, &v) in vals.iter().enumerate() {
                    let off = idx * 4;
                    dst[off..off + 4].copy_from_slice(&(v as f32).to_le_bytes());
                }
            }
            _ => {
                for (idx, &v) in vals.iter().enumerate() {
                    write_f64_at(dst, dtype, idx, v)?;
                }
            }
        }
    }
    upload_cpu_buf_to_device(device, cpu_buf)
}

fn encode_i32_to_device(device: Device, vals: &[i32], op: &str) -> FireResult<StorageBuffer> {
    let byte_len = checked_byte_len(vals.len(), DType::I32, op)?;
    let mut cpu_buf = cpu_pool().alloc_zeroed(byte_len)?;
    if !vals.is_empty() {
        let dst = cpu_buf.as_mut_slice();
        for (idx, &v) in vals.iter().enumerate() {
            let off = idx * 4;
            dst[off..off + 4].copy_from_slice(&v.to_le_bytes());
        }
    }
    upload_cpu_buf_to_device(device, cpu_buf)
}

fn encode_i64_to_device(device: Device, vals: &[i64], op: &str) -> FireResult<StorageBuffer> {
    let byte_len = checked_byte_len(vals.len(), DType::I64, op)?;
    let mut cpu_buf = cpu_pool().alloc_zeroed(byte_len)?;
    if !vals.is_empty() {
        let dst = cpu_buf.as_mut_slice();
        for (idx, &v) in vals.iter().enumerate() {
            let off = idx * 8;
            dst[off..off + 8].copy_from_slice(&v.to_le_bytes());
        }
    }
    upload_cpu_buf_to_device(device, cpu_buf)
}

#[inline]
fn record_device_op(device: Device) {
    match device {
        Device::Cpu => record_cpu_op(),
        Device::Igpu | Device::Cuda(_) | Device::Rocm(_) => record_fallback_op(),
        Device::Meta => record_meta_op(),
    }
}
