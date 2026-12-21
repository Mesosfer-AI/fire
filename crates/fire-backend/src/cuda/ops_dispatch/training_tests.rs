//! CUDA training kernel mock and device parity test suite.

mod norm_ce_rope_tests;
mod optim_embed_tests;

use fire_types::DType;

use crate::cuda::pool::CudaBuffer;
use crate::StorageBuffer;

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn read_f32s(buf: &CudaBuffer) -> Vec<f32> {
    buf.read_to_host_bytes()
        .expect("d2h")
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn f16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| DType::f32_to_f16_bits(v).to_le_bytes())
        .collect()
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| DType::f32_to_bf16_bits(v).to_le_bytes())
        .collect()
}

fn read_f16s(buf: &StorageBuffer) -> Vec<f32> {
    buf.copy_to_host_bytes()
        .expect("d2h f16")
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| DType::f16_bits_to_f32(u16::from_le_bytes(*c)))
        .collect()
}

fn read_bf16s(buf: &StorageBuffer) -> Vec<f32> {
    buf.copy_to_host_bytes()
        .expect("d2h bf16")
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| DType::bf16_bits_to_f32(u16::from_le_bytes(*c)))
        .collect()
}
