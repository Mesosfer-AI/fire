mod fake_quant;
mod int4_nf4;

use fire_types::{DType, Device};

use crate::StorageBuffer;

fn encode_float_bytes(vals: &[f64], dtype: DType) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * dtype.byte_size());
    for &v in vals {
        match dtype {
            DType::F64 => out.extend_from_slice(&v.to_le_bytes()),
            DType::F32 => out.extend_from_slice(&(v as f32).to_le_bytes()),
            DType::F16 => out.extend_from_slice(&DType::f32_to_f16_bits(v as f32).to_le_bytes()),
            DType::BF16 => out.extend_from_slice(&DType::f32_to_bf16_bits(v as f32).to_le_bytes()),
            other => panic!("unexpected float dtype {other}"),
        }
    }
    out
}

pub(super) fn decode_float_bytes(bytes: &[u8], dtype: DType) -> Vec<f64> {
    let stride = dtype.byte_size();
    let n = bytes.len() / stride;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let s = i * stride;
        let v = match dtype {
            DType::F64 => f64::from_le_bytes([
                bytes[s],
                bytes[s + 1],
                bytes[s + 2],
                bytes[s + 3],
                bytes[s + 4],
                bytes[s + 5],
                bytes[s + 6],
                bytes[s + 7],
            ]),
            DType::F32 => f64::from(f32::from_le_bytes([
                bytes[s],
                bytes[s + 1],
                bytes[s + 2],
                bytes[s + 3],
            ])),
            DType::F16 => f64::from(DType::f16_bits_to_f32(u16::from_le_bytes([
                bytes[s],
                bytes[s + 1],
            ]))),
            DType::BF16 => f64::from(DType::bf16_bits_to_f32(u16::from_le_bytes([
                bytes[s],
                bytes[s + 1],
            ]))),
            other => panic!("unexpected float dtype {other}"),
        };
        out.push(v);
    }
    out
}

pub(super) fn make_float_buf(dev: Device, vals: &[f64], dtype: DType) -> StorageBuffer {
    StorageBuffer::from_bytes(dev, &encode_float_bytes(vals, dtype)).expect("alloc float buf")
}

pub(super) fn make_u8_buf(dev: Device, vals: &[u8]) -> StorageBuffer {
    StorageBuffer::from_bytes(dev, vals).expect("alloc u8 buf")
}

pub(super) fn make_i32_buf(dev: Device, vals: &[i32]) -> StorageBuffer {
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    StorageBuffer::from_bytes(dev, &bytes).expect("alloc i32 buf")
}

pub(super) fn make_i64_buf(dev: Device, vals: &[i64]) -> StorageBuffer {
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    StorageBuffer::from_bytes(dev, &bytes).expect("alloc i64 buf")
}

pub(super) fn pack_nibbles_2d(rows: usize, cols: usize, nibbles: &[u8]) -> Vec<u8> {
    let packed_cols = cols.div_ceil(2);
    let mut out = vec![0u8; rows * packed_cols];
    for r in 0..rows {
        for c in 0..cols {
            let nib = nibbles[r * cols + c] & 0x0F;
            let idx = r * packed_cols + (c >> 1);
            if (c & 1) == 0 {
                out[idx] |= nib;
            } else {
                out[idx] |= nib << 4;
            }
        }
    }
    out
}

pub(super) fn pack_nibbles_flat(nibbles: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; nibbles.len().div_ceil(2)];
    for (i, &nib) in nibbles.iter().enumerate() {
        let n = nib & 0x0F;
        if (i & 1) == 0 {
            out[i >> 1] |= n;
        } else {
            out[i >> 1] |= n << 4;
        }
    }
    out
}

pub(super) fn assert_close(actual: &[f64], expected: &[f64], tol: f64, label: &str) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{label}: length mismatch {} vs {}",
        actual.len(),
        expected.len()
    );
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        if e.is_nan() {
            assert!(a.is_nan(), "{label}[{i}]: expected NaN, got {a}");
        } else {
            let diff = (a - e).abs();
            assert!(
                diff <= tol,
                "{label}[{i}]: actual={a} expected={e} diff={diff} > tol={tol}"
            );
        }
    }
}
