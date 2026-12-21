//! Unit tests for fused softcap15 CE, typed embedding cast/backward, dual QK RoPE+RMSNorm,
//! single-launch QKV split/pack, FP8 quantization, BTHD flash attention mask forwarding,
//! persistent cuBLAS workspace teardown, and mock CUDA Muon / scaled_mm paths.

mod fp8_attn_tests;
mod norm_rope_tests;

use fire_types::{DType, FireResult, Shape, Strides};

use crate::cuda::pool::CudaBuffer;
use crate::cuda::CudaContext;
use crate::{StorageBuffer, TensorView};

struct TestTensor {
    sb: StorageBuffer,
    sh: Shape,
    st: Strides,
    dt: DType,
}

impl TestTensor {
    fn from_buf(buf: CudaBuffer, dims: &[usize], dt: DType) -> Self {
        let sh = Shape::new(dims);
        let st = Strides::contiguous(&sh);
        Self {
            sb: StorageBuffer::Cuda(buf),
            sh,
            st,
            dt,
        }
    }

    fn from_bytes(ctx: &CudaContext, dims: &[usize], bytes: &[u8], dt: DType) -> FireResult<Self> {
        Ok(Self::from_buf(ctx.alloc_from_bytes(bytes)?, dims, dt))
    }

    fn floats(ctx: &CudaContext, dims: &[usize], vals: &[f32], dt: DType) -> FireResult<Self> {
        Self::from_bytes(ctx, dims, &encode_floats(vals, dt), dt)
    }

    fn zeros(ctx: &CudaContext, dims: &[usize], dt: DType) -> FireResult<Self> {
        let bytes = dims.iter().product::<usize>() * dt.byte_size();
        Ok(Self::from_buf(ctx.alloc_zeroed(bytes)?, dims, dt))
    }

    fn view(&self) -> TensorView<'_> {
        TensorView {
            buf: &self.sb,
            shape: &self.sh,
            strides: &self.st,
            offset: 0,
            dtype: self.dt,
        }
    }
}

fn encode_floats(vals: &[f32], dtype: DType) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * dtype.byte_size());
    for &v in vals {
        match dtype {
            DType::F32 => out.extend_from_slice(&v.to_le_bytes()),
            DType::F16 => out.extend_from_slice(&DType::f32_to_f16_bits(v).to_le_bytes()),
            DType::BF16 => out.extend_from_slice(&DType::f32_to_bf16_bits(v).to_le_bytes()),
            other => panic!("unsupported encode dtype {other}"),
        }
    }
    out
}

fn decode_floats(buf: &CudaBuffer, dtype: DType) -> Vec<f32> {
    let bytes = buf.read_to_host_bytes().expect("d2h");
    let eb = dtype.byte_size();
    assert_eq!(bytes.len() % eb, 0);
    bytes
        .chunks_exact(eb)
        .map(|c| match dtype {
            DType::F32 => f32::from_le_bytes([c[0], c[1], c[2], c[3]]),
            DType::F16 => DType::f16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])),
            DType::BF16 => DType::bf16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])),
            other => panic!("unsupported decode dtype {other}"),
        })
        .collect()
}

fn assert_close(label: &str, got: &[f32], exp: &[f32], tol: f32) {
    assert_eq!(got.len(), exp.len(), "{label}: length mismatch");
    for (i, (&g, &e)) in got.iter().zip(exp.iter()).enumerate() {
        if e.is_nan() {
            assert!(g.is_nan(), "{label}[{i}]: expected NaN, got {g}");
        } else {
            assert!(
                (g - e).abs() <= tol,
                "{label}[{i}]: got {g}, expected {e} (tol {tol})"
            );
        }
    }
}

fn det_vals(n: usize, seed: usize, scale: f32) -> Vec<f32> {
    (0..n)
        .map(|i| (((i.wrapping_mul(17).wrapping_add(seed) % 31) as f32) - 15.0) * scale)
        .collect()
}
