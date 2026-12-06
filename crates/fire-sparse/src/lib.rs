#![forbid(unsafe_code)]
//! Sparse (`COO`, `CSR`, differentiable `SpMM`) and jagged `NestedTensor` (including varlen SDPA).

pub mod coo;
pub mod csc_ops;
pub mod csr;
pub mod nested;
pub mod spmm;

pub use coo::SparseCooTensor;
pub use csc_ops::{
    sparse_log_softmax, sparse_softmax, sparse_sum, spdiags, spsolve, spsolve_csc, SparseCscTensor,
};
pub use csr::SparseCsrTensor;
pub use nested::{
    nested_scaled_dot_product_attention, nested_tensor, varlen_sdpa_seqs,
    varlen_sdpa_seqs_with_layout, NestedTensor, VarlenAttentionLayout,
};
pub use spmm::{sparse_addmm, sparse_mm_coo, sparse_mm_csr};

use std::sync::Arc;

use fire_tensor::custom_fn::apply_custom_function_multi;
use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, FireResult, Shape};

#[inline]
pub(crate) fn checked_add_usize(a: usize, b: usize, ctx: &str) -> FireResult<usize> {
    a.checked_add(b)
        .ok_or_else(|| FireError::InvalidArgument(format!("{ctx}: usize addition overflow")))
}

#[inline]
pub(crate) fn checked_mul_usize(a: usize, b: usize, ctx: &str) -> FireResult<usize> {
    a.checked_mul(b)
        .ok_or_else(|| FireError::InvalidArgument(format!("{ctx}: usize multiplication overflow")))
}

#[inline]
pub(crate) fn validate_index_dtype(dtype: DType, op: &str) -> FireResult<()> {
    if !matches!(dtype, DType::I32 | DType::I64) {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: index tensor must have I32 or I64 dtype, got {dtype}"
        )));
    }
    Ok(())
}

#[inline]
pub(crate) fn validate_float_dtype(dtype: DType, op: &str) -> FireResult<()> {
    if !dtype.is_floating_point() {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: expected floating-point dtype, got {dtype}"
        )));
    }
    Ok(())
}

#[inline]
pub(crate) fn validate_same_device(a: Device, b: Device, op: &str) -> FireResult<()> {
    if a != b {
        return Err(FireError::DeviceMismatch(format!(
            "{op}: device mismatch ({a} vs {b})"
        )));
    }
    Ok(())
}

#[inline]
pub(crate) fn validate_same_dtype(a: DType, b: DType, op: &str) -> FireResult<()> {
    if a != b {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: dtype mismatch ({a} vs {b})"
        )));
    }
    Ok(())
}

#[inline]
pub(crate) fn preferred_index_dtype(max_val: usize) -> DType {
    if max_val <= i32::MAX as usize {
        DType::I32
    } else {
        DType::I64
    }
}

pub(crate) fn scalar_tensor_like(val: f64, like: &Tensor) -> FireResult<Tensor> {
    let shape: &[usize] = if like.rank() == 0 { &[] } else { &[1] };
    Tensor::full_with_dtype(shape, val, like.dtype(), like.device())
}

/// Reads an `I32` or `I64` tensor into `Vec<usize>`, validating that every element lies in
/// `0..=max_val` (inclusive upper bound, suitable for CSR `crow_indices`).
pub(crate) fn read_indices_le(tensor: &Tensor, max_val: usize, op: &str) -> FireResult<Vec<usize>> {
    match tensor.dtype() {
        DType::I32 => {
            let raw = tensor.to_i32_vec()?;
            let mut out = Vec::with_capacity(raw.len());
            for v in raw {
                let u = usize::try_from(v).map_err(|_| {
                    FireError::OutOfBounds(format!(
                        "{op}: negative index {v} out of bounds for [0, {max_val}]"
                    ))
                })?;
                if u > max_val {
                    return Err(FireError::OutOfBounds(format!(
                        "{op}: index {v} exceeds upper bound {max_val}"
                    )));
                }
                out.push(u);
            }
            Ok(out)
        }
        DType::I64 => {
            let raw = tensor.to_i64_vec()?;
            let mut out = Vec::with_capacity(raw.len());
            for v in raw {
                let u = usize::try_from(v).map_err(|_| {
                    FireError::OutOfBounds(format!(
                        "{op}: negative index {v} out of bounds for [0, {max_val}]"
                    ))
                })?;
                if u > max_val {
                    return Err(FireError::OutOfBounds(format!(
                        "{op}: index {v} exceeds upper bound {max_val}"
                    )));
                }
                out.push(u);
            }
            Ok(out)
        }
        other => Err(FireError::DTypeMismatch(format!(
            "{op}: index tensor must have I32 or I64 dtype, got {other}"
        ))),
    }
}

/// Builds an `I32` or `I64` tensor on `device` from `usize` values with checked narrowing.
pub(crate) fn indices_from_usize(
    vals: &[usize],
    shape: &[usize],
    dtype: DType,
    device: Device,
    op: &str,
) -> FireResult<Tensor> {
    let shape_obj = Shape::try_new(shape)?;
    if shape_obj.numel() != vals.len() {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: expected {} index elements for shape {shape_obj}, got {}",
            shape_obj.numel(),
            vals.len()
        )));
    }
    if device == Device::Meta {
        return Tensor::zeros(shape, dtype, Device::Meta);
    }
    match dtype {
        DType::I32 => {
            let mut buf = Vec::with_capacity(vals.len());
            for &v in vals {
                let narrowed = i32::try_from(v).map_err(|_| {
                    FireError::InvalidArgument(format!("{op}: index {v} exceeds I32::MAX"))
                })?;
                buf.push(narrowed);
            }
            Tensor::from_i32(&buf, shape, device)
        }
        DType::I64 => {
            let mut buf = Vec::with_capacity(vals.len());
            for &v in vals {
                let narrowed = i64::try_from(v).map_err(|_| {
                    FireError::InvalidArgument(format!("{op}: index {v} exceeds I64::MAX"))
                })?;
                buf.push(narrowed);
            }
            Tensor::from_i64(&buf, shape, device)
        }
        other => Err(FireError::DTypeMismatch(format!(
            "{op}: index tensor must have I32 or I64 dtype, got {other}"
        ))),
    }
}

/// Encodes `f32` values into any floating-point `DType` tensor on `device`.
pub(crate) fn f32_vec_to_float_tensor(
    vals: &[f32],
    shape: &[usize],
    dtype: DType,
    device: Device,
) -> FireResult<Tensor> {
    let shape_obj = Shape::try_new(shape)?;
    if shape_obj.numel() != vals.len() {
        return Err(FireError::ShapeMismatch(format!(
            "float tensor encoding expected {} elements for shape {shape_obj}, got {}",
            shape_obj.numel(),
            vals.len()
        )));
    }
    if device == Device::Meta {
        return Tensor::zeros(shape, dtype, Device::Meta);
    }
    match dtype {
        DType::F32 => Tensor::from_f32(vals, shape, device),
        DType::F64 => {
            let wide: Vec<f64> = vals.iter().map(|&v| f64::from(v)).collect();
            Tensor::from_f64(&wide, shape, device)
        }
        DType::F16 => {
            let byte_len = checked_mul_usize(vals.len(), 2, "f16 encode")?;
            let mut bytes = Vec::with_capacity(byte_len);
            for &v in vals {
                bytes.extend_from_slice(&DType::f32_to_f16_bits(v).to_le_bytes());
            }
            Tensor::from_bytes(&bytes, shape, DType::F16, device)
        }
        DType::BF16 => {
            let byte_len = checked_mul_usize(vals.len(), 2, "bf16 encode")?;
            let mut bytes = Vec::with_capacity(byte_len);
            for &v in vals {
                bytes.extend_from_slice(&DType::f32_to_bf16_bits(v).to_le_bytes());
            }
            Tensor::from_bytes(&bytes, shape, DType::BF16, device)
        }
        DType::F8E4M3Fn => {
            let bytes: Vec<u8> = vals
                .iter()
                .map(|&v| DType::f32_to_f8e4m3fn_bits(v))
                .collect();
            Tensor::from_bytes(&bytes, shape, DType::F8E4M3Fn, device)
        }
        DType::F8E5M2 => {
            let bytes: Vec<u8> = vals.iter().map(|&v| DType::f32_to_f8e5m2_bits(v)).collect();
            Tensor::from_bytes(&bytes, shape, DType::F8E5M2, device)
        }
        other => Err(FireError::DTypeMismatch(format!(
            "Expected floating-point dtype, got {other}"
        ))),
    }
}

/// Attaches a zero-gradient autograd edge from `input` to `output_raw` (used for empty/zero-nnz
/// sparse or nested ops so autograd connectivity is never silently dropped).
pub(crate) fn attach_zero_grad_like(input: &Tensor, output_raw: Tensor) -> FireResult<Tensor> {
    let in_dims = input.dims().to_vec();
    let in_dtype = input.dtype();
    let in_device = input.device();
    apply_custom_function_multi(
        std::slice::from_ref(input),
        output_raw,
        &[],
        Arc::new(move |_saved, _grad_out| {
            Ok(vec![Some(Tensor::zeros(&in_dims, in_dtype, in_device)?)])
        }),
    )
}
