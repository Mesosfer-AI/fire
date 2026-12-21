use fire_types::{DType, Device, FireError, FireResult, Shape, Strides};

use crate::{StorageBuffer, TensorView};

use super::*;

fn pack_c64_bytes(vals: &[(f32, f32)]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 8);
    for &(r, i) in vals {
        out.extend_from_slice(&r.to_le_bytes());
        out.extend_from_slice(&i.to_le_bytes());
    }
    out
}

fn decode_c64_bytes(bytes: &[u8]) -> Vec<(f32, f32)> {
    bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| {
            (
                f32::from_le_bytes([c[0], c[1], c[2], c[3]]),
                f32::from_le_bytes([c[4], c[5], c[6], c[7]]),
            )
        })
        .collect()
}

fn pack_f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

#[test]
fn cpu_and_igpu_fft_and_complex64_zero_fallback() -> FireResult<()> {
    let sig_c: Vec<(f32, f32)> = (0..7)
        .map(|k| ((k as f32 * 0.7 + 0.1).sin(), (k as f32 * 1.1 - 0.3).cos()))
        .collect();
    let sig_r: Vec<f32> = (0..8).map(|k| (k as f32 * 0.5 + 0.2).sin()).collect();
    let shape7 = Shape::new(&[7]);
    let st7 = Strides::contiguous(&shape7);
    let shape8 = Shape::new(&[8]);
    let st8 = Strides::contiguous(&shape8);

    let buf_c_cpu = StorageBuffer::from_bytes(Device::Cpu, &pack_c64_bytes(&sig_c))?;
    let vc_cpu = TensorView {
        buf: &buf_c_cpu,
        shape: &shape7,
        strides: &st7,
        offset: 0,
        dtype: DType::Complex64,
    };
    let (s_f7, dt_f7, b_f7_cpu) = dispatch_fft_1d(vc_cpu, 7, 0, false, FftNorm::Backward)?;
    assert_eq!(s_f7.dims(), &[7]);
    assert_eq!(dt_f7, DType::Complex64);
    let vf7_cpu = TensorView {
        buf: &b_f7_cpu,
        shape: &s_f7,
        strides: &st7,
        offset: 0,
        dtype: DType::Complex64,
    };
    let (_, _, b_i7_cpu) = dispatch_fft_1d(vf7_cpu, 7, 0, true, FftNorm::Backward)?;
    let rec_cpu = decode_c64_bytes(&b_i7_cpu.copy_to_host_bytes()?);
    for (idx, (&(ar, ai), &(br, bi))) in rec_cpu.iter().zip(&sig_c).enumerate() {
        assert!(
            (ar - br).abs() < 1e-5 && (ai - bi).abs() < 1e-5,
            "CPU Bluestein N=7 roundtrip mismatch at {idx}: ({ar},{ai}) vs ({br},{bi})"
        );
    }

    if !crate::igpu_is_available() {
        return Ok(());
    }

    let buf_c_gpu = StorageBuffer::from_bytes(Device::Igpu, &pack_c64_bytes(&sig_c))?;
    let buf_r_gpu = StorageBuffer::from_bytes(Device::Igpu, &pack_f32_bytes(&sig_r))?;
    let vc_gpu = TensorView {
        buf: &buf_c_gpu,
        shape: &shape7,
        strides: &st7,
        offset: 0,
        dtype: DType::Complex64,
    };
    let vr_gpu = TensorView {
        buf: &buf_r_gpu,
        shape: &shape8,
        strides: &st8,
        offset: 0,
        dtype: DType::F32,
    };

    let before = crate::execution_stats();

    // Pointwise Complex64 ops on iGPU
    let b_mul = dispatch_complex_binary(ComplexBinaryOp::Mul, vc_gpu, vc_gpu, &shape7)?;
    let b_div = dispatch_complex_binary(
        ComplexBinaryOp::Div,
        TensorView {
            buf: &b_mul,
            shape: &shape7,
            strides: &st7,
            offset: 0,
            dtype: DType::Complex64,
        },
        vc_gpu,
        &shape7,
    )?;
    let (_, b_abs) = dispatch_complex_unary(ComplexUnaryOp::Abs, vc_gpu)?;
    let (_, b_ang) = dispatch_complex_unary(ComplexUnaryOp::Angle, vc_gpu)?;
    let _b_pol = dispatch_complex_pack_or_polar(
        TensorView {
            buf: &b_abs,
            shape: &shape7,
            strides: &st7,
            offset: 0,
            dtype: DType::F32,
        },
        TensorView {
            buf: &b_ang,
            shape: &shape7,
            strides: &st7,
            offset: 0,
            dtype: DType::F32,
        },
        true,
    )?;

    // Prime N=7, N=3 (odd log2 Bluestein), N=5, and power-of-2 N=8 rfft/irfft on iGPU
    let (_, _, b_f7_gpu) = dispatch_fft_1d(vc_gpu, 7, 0, false, FftNorm::Backward)?;
    let (_, _, b_f3_gpu) = dispatch_fft_1d(vc_gpu, 3, 0, false, FftNorm::Ortho)?;
    let (s_r8, _, b_r8_gpu) = dispatch_rfft_1d(vr_gpu, 8, 0, FftNorm::Ortho)?;
    let st5 = Strides::contiguous(&s_r8);
    let (_, _, b_ir8_gpu) = dispatch_irfft_1d(
        TensorView {
            buf: &b_r8_gpu,
            shape: &s_r8,
            strides: &st5,
            offset: 0,
            dtype: DType::Complex64,
        },
        8,
        0,
        FftNorm::Ortho,
    )?;

    let after = crate::execution_stats();
    assert_eq!(
        after.cpu_fallback_ops - before.cpu_fallback_ops,
        0,
        "Expected zero CPU fallbacks on live iGPU for Complex64 + FFT kernels"
    );
    assert!(after.igpu_ops > before.igpu_ops);

    // Verify numerical parity with CPU!
    let f7_cpu = decode_c64_bytes(&b_f7_cpu.copy_to_host_bytes()?);
    let f7_gpu = decode_c64_bytes(&b_f7_gpu.copy_to_host_bytes()?);
    for (idx, (&(ar, ai), &(br, bi))) in f7_gpu.iter().zip(&f7_cpu).enumerate() {
        assert!(
            (ar - br).abs() < 1e-4 && (ai - bi).abs() < 1e-4,
            "iGPU vs CPU Bluestein N=7 mismatch at {idx}: ({ar},{ai}) vs ({br},{bi})"
        );
    }
    let (_, _, b_f3_cpu) = dispatch_fft_1d(vc_cpu, 3, 0, false, FftNorm::Ortho)?;
    let f3_cpu = decode_c64_bytes(&b_f3_cpu.copy_to_host_bytes()?);
    let f3_gpu = decode_c64_bytes(&b_f3_gpu.copy_to_host_bytes()?);
    for (idx, (&(ar, ai), &(br, bi))) in f3_gpu.iter().zip(&f3_cpu).enumerate() {
        assert!(
            (ar - br).abs() < 1e-4 && (ai - bi).abs() < 1e-4,
            "iGPU vs CPU Bluestein N=3 mismatch at {idx}: ({ar},{ai}) vs ({br},{bi})"
        );
    }
    let div_gpu = decode_c64_bytes(&b_div.copy_to_host_bytes()?);
    for (idx, (&(ar, ai), &(br, bi))) in div_gpu.iter().zip(&sig_c).enumerate() {
        assert!(
            (ar - br).abs() < 1e-4 && (ai - bi).abs() < 1e-4,
            "iGPU (z*z)/z mismatch at {idx}: ({ar},{ai}) vs ({br},{bi})"
        );
    }
    let ir8_gpu = b_ir8_gpu.copy_to_host_f32()?;
    for (idx, (&a, &b)) in ir8_gpu.iter().zip(&sig_r).enumerate() {
        assert!(
            (a - b).abs() < 1e-4,
            "iGPU irfft(rfft) N=8 mismatch at {idx}: {a} vs {b}"
        );
    }
    Ok(())
}

#[test]
fn fft_helpers_reject_oob_dim_and_zero_hop() -> FireResult<()> {
    let pool = crate::cpu_pool();
    let c_s = Shape::new(&[4]);
    let c_st = Strides::contiguous(&c_s);
    let c_b = StorageBuffer::from_bytes(Device::Cpu, &pack_c64_bytes(&[(1.0, 0.0); 4]))?;
    let vc = TensorView {
        buf: &c_b,
        shape: &c_s,
        strides: &c_st,
        offset: 0,
        dtype: DType::Complex64,
    };
    assert!(matches!(
        run_scale_rfft_bins_cpu(pool, vc, 1, 6, 2.0),
        Err(FireError::InvalidArgument(_))
    ));

    let f_s = Shape::new(&[1, 2, 4]);
    let f_st = Strides::contiguous(&f_s);
    let f_b = StorageBuffer::from_bytes(Device::Cpu, &pack_f32_bytes(&[1.0; 8]))?;
    let vf = TensorView {
        buf: &f_b,
        shape: &f_s,
        strides: &f_st,
        offset: 0,
        dtype: DType::F32,
    };
    assert!(matches!(
        run_overlap_add_cpu(pool, vf, 0, 8),
        Err(FireError::InvalidArgument(_))
    ));
    Ok(())
}
