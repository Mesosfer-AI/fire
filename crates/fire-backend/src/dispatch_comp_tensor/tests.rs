mod distance_search_hist;
mod scan_float_bitwise;

use fire_types::{DType, Device, FireResult, Shape, Strides};

use crate::{igpu_is_available, StorageBuffer, TensorView};

pub(super) fn test_devices() -> Vec<Device> {
    let mut devs = vec![Device::Cpu];
    if igpu_is_available() {
        devs.push(Device::Igpu);
    }
    devs
}

pub(super) fn make_f32(dev: Device, data: &[f32]) -> FireResult<StorageBuffer> {
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for &v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    StorageBuffer::from_bytes(dev, &bytes)
}

pub(super) fn make_f64(dev: Device, data: &[f64]) -> FireResult<StorageBuffer> {
    let mut bytes = Vec::with_capacity(data.len() * 8);
    for &v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    StorageBuffer::from_bytes(dev, &bytes)
}

pub(super) fn make_f16(dev: Device, data: &[f32]) -> FireResult<StorageBuffer> {
    let mut bytes = Vec::with_capacity(data.len() * 2);
    for &v in data {
        bytes.extend_from_slice(&DType::f32_to_f16_bits(v).to_le_bytes());
    }
    StorageBuffer::from_bytes(dev, &bytes)
}

pub(super) fn make_bf16(dev: Device, data: &[f32]) -> FireResult<StorageBuffer> {
    let mut bytes = Vec::with_capacity(data.len() * 2);
    for &v in data {
        bytes.extend_from_slice(&DType::f32_to_bf16_bits(v).to_le_bytes());
    }
    StorageBuffer::from_bytes(dev, &bytes)
}

pub(super) fn make_i32(dev: Device, data: &[i32]) -> FireResult<StorageBuffer> {
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for &v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    StorageBuffer::from_bytes(dev, &bytes)
}

pub(super) fn make_i64(dev: Device, data: &[i64]) -> FireResult<StorageBuffer> {
    let mut bytes = Vec::with_capacity(data.len() * 8);
    for &v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    StorageBuffer::from_bytes(dev, &bytes)
}

pub(super) fn make_i8(dev: Device, data: &[i8]) -> FireResult<StorageBuffer> {
    let bytes: Vec<u8> = data.iter().map(|&x| x as u8).collect();
    StorageBuffer::from_bytes(dev, &bytes)
}

pub(super) fn make_u8(dev: Device, data: &[u8]) -> FireResult<StorageBuffer> {
    StorageBuffer::from_bytes(dev, data)
}

pub(super) fn make_bool(dev: Device, data: &[bool]) -> FireResult<StorageBuffer> {
    let bytes: Vec<u8> = data.iter().map(|&b| u8::from(b)).collect();
    StorageBuffer::from_bytes(dev, &bytes)
}

pub(super) fn read_f16(buf: &StorageBuffer) -> FireResult<Vec<f32>> {
    let bytes = buf.copy_to_host_bytes()?;
    let (chunks, _) = bytes.as_chunks::<2>();
    Ok(chunks
        .iter()
        .map(|&c| DType::f16_bits_to_f32(u16::from_le_bytes(c)))
        .collect())
}

pub(super) fn read_bf16(buf: &StorageBuffer) -> FireResult<Vec<f32>> {
    let bytes = buf.copy_to_host_bytes()?;
    let (chunks, _) = bytes.as_chunks::<2>();
    Ok(chunks
        .iter()
        .map(|&c| DType::bf16_bits_to_f32(u16::from_le_bytes(c)))
        .collect())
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

pub(super) fn assert_close(actual: &[f32], expected: &[f32], tol: f32, ctx: &str) {
    assert_eq!(actual.len(), expected.len(), "{ctx}: length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        if e.is_nan() {
            assert!(a.is_nan(), "{ctx}[{i}]: expected NaN, got {a}");
        } else if e.is_infinite() {
            assert_eq!(a, e, "{ctx}[{i}]: expected {e}, got {a}");
        } else {
            assert!(
                (a - e).abs() <= tol,
                "{ctx}[{i}]: actual={a}, expected={e}, diff={} > tol={tol}",
                (a - e).abs()
            );
        }
    }
}
