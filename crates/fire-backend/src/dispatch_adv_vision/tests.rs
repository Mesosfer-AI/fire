mod grid_metric_losses;
mod pool_norm3d;

use fire_types::{DType, Device, FireResult, Shape, Strides};

use crate::{StorageBuffer, TensorView};

pub(super) fn make_f32_buf(dev: Device, vals: &[f32]) -> FireResult<StorageBuffer> {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    StorageBuffer::from_bytes(dev, &bytes)
}

pub(super) fn make_f64_buf(vals: &[f64]) -> FireResult<StorageBuffer> {
    let mut bytes = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    StorageBuffer::from_bytes(Device::Cpu, &bytes)
}

pub(super) fn make_f16_buf(dev: Device, vals: &[f32]) -> FireResult<StorageBuffer> {
    let mut bytes = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        bytes.extend_from_slice(&DType::f32_to_f16_bits(v).to_le_bytes());
    }
    StorageBuffer::from_bytes(dev, &bytes)
}

pub(super) fn make_bf16_buf(dev: Device, vals: &[f32]) -> FireResult<StorageBuffer> {
    let mut bytes = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        bytes.extend_from_slice(&DType::f32_to_bf16_bits(v).to_le_bytes());
    }
    StorageBuffer::from_bytes(dev, &bytes)
}

pub(super) fn make_i32_buf(dev: Device, vals: &[i32]) -> FireResult<StorageBuffer> {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    StorageBuffer::from_bytes(dev, &bytes)
}

pub(super) fn make_i64_buf(dev: Device, vals: &[i64]) -> FireResult<StorageBuffer> {
    let mut bytes = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    StorageBuffer::from_bytes(dev, &bytes)
}

pub(super) fn read_float_vec(buf: &StorageBuffer, dtype: DType) -> FireResult<Vec<f32>> {
    let bytes = buf.copy_to_host_bytes()?;
    let elem_sz = dtype.byte_size();
    let n = bytes.len() / elem_sz;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push(crate::cpu::read_float_at(&bytes, dtype, i)?);
    }
    Ok(out)
}

pub(super) fn view<'a>(
    buf: &'a StorageBuffer,
    shape: &'a Shape,
    strides: &'a Strides,
    dtype: DType,
) -> TensorView<'a> {
    TensorView {
        buf,
        shape,
        strides,
        offset: 0,
        dtype,
    }
}

pub(super) fn assert_close_f32(actual: &[f32], expected: &[f32], tol: f32, ctx: &str) {
    assert_eq!(actual.len(), expected.len(), "{ctx}: length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        let diff = (a - e).abs();
        assert!(
            diff <= tol,
            "{ctx}[{i}]: actual={a}, expected={e}, diff={diff} > tol={tol}"
        );
    }
}

pub(super) fn assert_close_f64(actual: &[f64], expected: &[f64], tol: f64, ctx: &str) {
    assert_eq!(actual.len(), expected.len(), "{ctx}: length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        let diff = (a - e).abs();
        assert!(
            diff <= tol,
            "{ctx}[{i}]: actual={a}, expected={e}, diff={diff} > tol={tol}"
        );
    }
}

pub(super) fn det_vals_f64(n: usize, seed: f64) -> Vec<f64> {
    (0..n)
        .map(|i| ((i as f64 + 1.0) * 0.37 + seed * 1.13).sin() * 1.3 + 0.15)
        .collect()
}

pub(super) fn det_vals_f32(n: usize, seed: f64) -> Vec<f32> {
    det_vals_f64(n, seed)
        .into_iter()
        .map(|v| v as f32)
        .collect()
}

pub(super) fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}
