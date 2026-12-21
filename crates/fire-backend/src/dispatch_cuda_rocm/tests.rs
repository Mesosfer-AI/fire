mod core_ops;
mod spatial_linalg;

use fire_types::Device;

use super::upload_to_discrete_gpu;
use crate::StorageBuffer;

pub(super) fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

pub(super) fn read_f32s(buf: &StorageBuffer) -> Vec<f32> {
    buf.copy_to_host_bytes()
        .expect("d2h")
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

pub(super) fn upload_f32(dev: Device, vals: &[f32]) -> StorageBuffer {
    upload_to_discrete_gpu(dev, &f32_bytes(vals)).expect("upload f32")
}

pub(super) fn cpu_f32(vals: &[f32]) -> StorageBuffer {
    StorageBuffer::from_bytes(Device::Cpu, &f32_bytes(vals)).expect("cpu f32")
}

pub(super) fn assert_close(actual: &[f32], expected: &[f32], tol: f32, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (idx, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            (a - e).abs() <= tol || (a.is_nan() && e.is_nan()),
            "{label}[{idx}]: got {a}, expected {e} (tol={tol})"
        );
    }
}
