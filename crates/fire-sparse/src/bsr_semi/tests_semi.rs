use fire_tensor::{gradcheck, GradcheckConfig, Tensor};
use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::csr::SparseCsrTensor;

use super::tests_block::{assert_close_f32, assert_close_f64};
use super::{
    bsc_mm, bsr_mm, sampled_addmm, semi_structured_linear, semi_structured_mm, SparseBscTensor,
    SparseBsrTensor, SparseSemiStructuredTensor,
};

const fn pack_2_4(i0: u8, i1: u8) -> u8 {
    i0 | (i1 << 2)
}

#[test]
fn semi_structured_2_4_validation_pruning_mm_linear_and_gradcheck() -> FireResult<()> {
    // 1. K % 4 != 0 rejected
    let bad_k = Tensor::zeros(&[2, 6], DType::F32, Device::Cpu)?;
    assert!(matches!(
        SparseSemiStructuredTensor::from_dense(&bad_k, false),
        Err(FireError::InvalidArgument(_))
    ));

    // 2. prune_to_2_4 = false rejects >2 non-zeros in any 4-element group
    let too_dense = Tensor::from_f32(
        &[1.0, 2.0, 3.0, 0.0, 0.0, 1.0, 0.0, 2.0],
        &[2, 4],
        Device::Cpu,
    )?;
    assert!(matches!(
        SparseSemiStructuredTensor::from_dense(&too_dense, false),
        Err(FireError::InvalidArgument(_))
    ));

    // 3. prune_to_2_4 = false accepts <=2 non-zeros (including 0 or 1 non-zero groups)
    let valid_2_4 = Tensor::from_f64(
        &[
            0.0, 1.5, 0.0, -2.5, 0.0, 0.0, 0.0, 0.0, // row 0: (1,3) and (0,1)
            3.0, 0.0, 0.0, 0.0, -0.5, 0.0, 4.0, 0.0, // row 1: (0,1) and (0,2)
        ],
        &[2, 8],
        Device::Cpu,
    )?;
    let sp_valid = SparseSemiStructuredTensor::from_dense(&valid_2_4, false)?;
    assert_eq!(sp_valid.shape().dims(), &[2, 8]);
    assert_eq!(sp_valid.compressed_values().dims(), &[2, 4]);
    assert_eq!(sp_valid.metadata().dims(), &[2, 2]);
    assert_eq!(sp_valid.metadata().dtype(), DType::U8);
    assert_eq!(
        sp_valid.metadata().to_bytes()?,
        vec![
            pack_2_4(1, 3),
            pack_2_4(0, 1),
            pack_2_4(0, 1),
            pack_2_4(0, 2),
        ]
    );
    assert_close_f64(
        "semi_roundtrip",
        &sp_valid.to_dense()?.to_f64_vec()?,
        &valid_2_4.to_f64_vec()?,
        1e-14,
    );

    // 4. prune_to_2_4 = true keeps 2 largest-magnitude elements, breaking ties by lower index
    let to_prune = Tensor::from_f64(
        &[
            1.0, 2.0, -2.0, 2.0, // tie among idx 1,2,3 (mag 2.0) -> keeps (1, 2)
            -3.0, 1.0, 4.0, -2.0, // top 2 are idx 0 (-3) and idx 2 (4) -> keeps (0, 2)
        ],
        &[2, 4],
        Device::Cpu,
    )?;
    let pruned = SparseSemiStructuredTensor::from_dense(&to_prune, true)?;
    assert_eq!(
        pruned.metadata().to_bytes()?,
        vec![pack_2_4(1, 2), pack_2_4(0, 2)]
    );
    assert_close_f64(
        "semi_pruned_comp",
        &pruned.compressed_values().to_f64_vec()?,
        &[2.0, -2.0, -3.0, 4.0],
        1e-14,
    );
    assert_close_f64(
        "semi_pruned_dense",
        &pruned.to_dense()?.to_f64_vec()?,
        &[0.0, 2.0, -2.0, 0.0, -3.0, 0.0, 4.0, 0.0],
        1e-14,
    );

    // 5. semi_structured_mm forward parity and F64 gradcheck wrt BOTH compressed_values and rhs
    let rhs = Tensor::from_f64(
        &[
            0.4, -0.9, 1.1, //
            -0.2, 0.7, 0.3, //
            1.3, -0.5, 0.8, //
            -1.1, 0.6, -0.4, //
            0.9, 1.2, -0.7, //
            -0.3, 0.2, 1.4, //
            0.5, -1.0, 0.6, //
            -0.8, 0.4, -1.2,
        ],
        &[8, 3],
        Device::Cpu,
    )?
    .with_requires_grad(true);

    let mm_out = semi_structured_mm(&sp_valid, &rhs)?;
    let mm_ref = valid_2_4.matmul(&rhs)?;
    assert_close_f64(
        "semi_mm_f64",
        &mm_out.to_f64_vec()?,
        &mm_ref.to_f64_vec()?,
        1e-12,
    );

    let comp_vals = sp_valid
        .compressed_values()
        .detach()
        .with_requires_grad(true);
    let meta = sp_valid.metadata().clone();
    gradcheck(
        |ins| {
            let s =
                SparseSemiStructuredTensor::new(ins[0].clone(), meta.clone(), Shape::new(&[2, 8]))?;
            semi_structured_mm(&s, &ins[1])
        },
        &[&comp_vals, &rhs],
        GradcheckConfig::default(),
    )?;

    // 6. semi_structured_linear (3D [2, 3, 8] and 1D [8]) with bias + F64 gradcheck
    let x3d = Tensor::from_f64(
        &(0..48)
            .map(|i| ((i as f64) * 0.17 - 2.0).sin())
            .collect::<Vec<_>>(),
        &[2, 3, 8],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    let bias = Tensor::from_f64(&[0.35, -0.8], &[2], Device::Cpu)?.with_requires_grad(true);

    let lin_out = semi_structured_linear(&x3d, &sp_valid, Some(&bias))?;
    let lin_ref = x3d.matmul(&valid_2_4.t()?)?.add(&bias)?;
    assert_eq!(lin_out.dims(), &[2, 3, 2]);
    assert_close_f64(
        "semi_linear_3d",
        &lin_out.to_f64_vec()?,
        &lin_ref.to_f64_vec()?,
        1e-12,
    );

    let x1d = Tensor::from_f64(
        &[0.5, -0.3, 1.2, 0.8, -0.4, 0.9, 0.2, -1.1],
        &[8],
        Device::Cpu,
    )?;
    let lin_1d = semi_structured_linear(&x1d, &sp_valid, None)?;
    let lin_1d_ref = x1d.unsqueeze(0)?.matmul(&valid_2_4.t()?)?.squeeze()?;
    assert_eq!(lin_1d.dims(), &[2]);
    assert_close_f64(
        "semi_linear_1d",
        &lin_1d.to_f64_vec()?,
        &lin_1d_ref.to_f64_vec()?,
        1e-12,
    );

    gradcheck(
        |ins| {
            let w =
                SparseSemiStructuredTensor::new(ins[1].clone(), meta.clone(), Shape::new(&[2, 8]))?;
            semi_structured_linear(&ins[0], &w, Some(&ins[2]))
        },
        &[&x3d, &comp_vals, &bias],
        GradcheckConfig::default(),
    )?;

    // 7. F16/BF16 and Meta support
    for dt in [DType::F32, DType::F16, DType::BF16] {
        let w_dt = SparseSemiStructuredTensor::from_dense(&valid_2_4.to_dtype(dt)?, false)?;
        assert_eq!(w_dt.dtype(), dt);
        let b_dt = rhs.detach().to_dtype(dt)?;
        let y_dt = semi_structured_mm(&w_dt, &b_dt)?;
        assert_eq!(y_dt.dtype(), dt);
        assert_close_f32(
            "semi_mm_dt",
            &y_dt.to_f32_vec()?,
            &mm_ref.to_f32_vec()?,
            5e-2,
        );
    }

    let m_w = SparseSemiStructuredTensor::from_dense(
        &Tensor::zeros(&[4, 8], DType::F32, Device::Meta)?,
        true,
    )?;
    let m_x = Tensor::zeros(&[2, 3, 8], DType::F32, Device::Meta)?.with_requires_grad(true);
    let m_b = Tensor::zeros(&[4], DType::F32, Device::Meta)?.with_requires_grad(true);
    let m_y = semi_structured_linear(&m_x, &m_w, Some(&m_b))?;
    assert_eq!(m_y.device(), Device::Meta);
    assert_eq!(m_y.dims(), &[2, 3, 4]);
    assert!(m_y.requires_grad());
    Ok(())
}

#[test]
fn semi_structured_2_4_metadata_strict_validation() -> FireResult<()> {
    let comp = Tensor::from_f32(&[1.0, 2.0], &[1, 2], Device::Cpu)?;

    // Upper-bit-nonzero bytes must be rejected
    for byte in [0x14u8, 0x24, 0x48, 0x84, 0xf4, 0xff] {
        let meta = Tensor::from_bytes(&[byte], &[1, 1], DType::U8, Device::Cpu)?;
        assert!(
            matches!(
                SparseSemiStructuredTensor::new(comp.clone(), meta, Shape::new(&[1, 4])),
                Err(FireError::InvalidArgument(_))
            ),
            "expected upper-bit-nonzero metadata byte 0x{byte:02x} to be rejected"
        );
    }

    // Duplicate index pairs (i0 == i1) must be rejected
    for byte in [0x00u8, 0x05, 0x0a, 0x0f] {
        let meta = Tensor::from_bytes(&[byte], &[1, 1], DType::U8, Device::Cpu)?;
        assert!(
            matches!(
                SparseSemiStructuredTensor::new(comp.clone(), meta, Shape::new(&[1, 4])),
                Err(FireError::InvalidArgument(_))
            ),
            "expected duplicate metadata byte 0x{byte:02x} to be rejected"
        );
    }

    // Reversed index pairs (i0 > i1) must be rejected
    for byte in [0x01u8, 0x02, 0x03, 0x06, 0x07, 0x0b] {
        let meta = Tensor::from_bytes(&[byte], &[1, 1], DType::U8, Device::Cpu)?;
        assert!(
            matches!(
                SparseSemiStructuredTensor::new(comp.clone(), meta, Shape::new(&[1, 4])),
                Err(FireError::InvalidArgument(_))
            ),
            "expected reversed metadata byte 0x{byte:02x} to be rejected"
        );
    }

    // All 6 canonical pairs (0 <= i0 < i1 <= 3) must be accepted
    for byte in [0x04u8, 0x08, 0x0c, 0x09, 0x0d, 0x0e] {
        let meta = Tensor::from_bytes(&[byte], &[1, 1], DType::U8, Device::Cpu)?;
        assert!(
            SparseSemiStructuredTensor::new(comp.clone(), meta, Shape::new(&[1, 4])).is_ok(),
            "expected canonical metadata byte 0x{byte:02x} to be accepted"
        );
    }
    Ok(())
}

#[test]
fn bsr_bsc_sampled_and_semi_igpu_parity_when_available() -> FireResult<()> {
    let _guard = crate::IGPU_STATS_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if !fire_backend::igpu_is_available() {
        if std::env::var("FIRE_ALLOW_NO_IGPU").as_deref() == Ok("1") {
            return Ok(());
        }
        panic!(
            "Expected local OpenCL iGPU to be available (set FIRE_ALLOW_NO_IGPU=1 on CPU-only runners)"
        );
    }
    let dense_cpu = Tensor::from_f32(
        &[
            0.0, 1.5, 0.0, -2.0, //
            3.0, 0.0, 0.0, 0.0, //
            0.0, 0.0, 2.5, -1.0, //
            0.0, 0.0, 0.5, 4.0,
        ],
        &[4, 4],
        Device::Cpu,
    )?;
    let rhs_cpu = Tensor::from_f32(
        &[0.5, -0.3, 1.2, 0.7, -0.8, 1.4, 0.9, -1.1],
        &[4, 2],
        Device::Cpu,
    )?;

    let dense_gpu = dense_cpu.to_device(Device::Igpu)?;
    let rhs_gpu = rhs_cpu.to_device(Device::Igpu)?.with_requires_grad(true);

    // BSR on Igpu (forward + native dispatch telemetry + backward)
    let bsr_gpu = SparseBsrTensor::from_dense(&dense_gpu, (2, 2))?;
    let before_bsr = fire_backend::execution_stats();
    let bsr_out = bsr_mm(&bsr_gpu, &rhs_gpu)?;
    let after_bsr = fire_backend::execution_stats();
    assert!(
        after_bsr.igpu_ops > before_bsr.igpu_ops,
        "bsr_mm on Igpu must execute natively (before={}, after={})",
        before_bsr.igpu_ops,
        after_bsr.igpu_ops
    );
    assert_eq!(
        after_bsr.cpu_fallback_ops, before_bsr.cpu_fallback_ops,
        "bsr_mm on Igpu must run with zero CPU fallback"
    );
    let ref_out = dense_cpu.matmul(&rhs_cpu)?.to_f32_vec()?;
    assert_eq!(bsr_out.device(), Device::Igpu);
    assert_close_f32("igpu_bsr_mm", &bsr_out.to_f32_vec()?, &ref_out, 1e-4);
    bsr_out.sum_dims(&[], false)?.backward()?;
    let rhs_cpu_rg = rhs_cpu.detach().with_requires_grad(true);
    dense_cpu
        .matmul(&rhs_cpu_rg)?
        .sum_dims(&[], false)?
        .backward()?;
    assert_close_f32(
        "igpu_bsr_mm_grad_rhs",
        &rhs_gpu
            .grad()
            .ok_or_else(|| FireError::BackendError("missing gpu grad".into()))?
            .to_f32_vec()?,
        &rhs_cpu_rg
            .grad()
            .ok_or_else(|| FireError::BackendError("missing cpu grad".into()))?
            .to_f32_vec()?,
        1e-4,
    );

    // BSC on Igpu
    let bsc_gpu = SparseBscTensor::from_dense(&dense_gpu, (2, 2))?;
    let bsc_out = bsc_mm(&bsc_gpu, &rhs_gpu.detach())?;
    assert_eq!(bsc_out.device(), Device::Igpu);
    assert_close_f32("igpu_bsc_mm", &bsc_out.to_f32_vec()?, &ref_out, 1e-4);

    // sampled_addmm on Igpu (forward + native dispatch telemetry + backward wrt mat1)
    let csr_cpu = SparseCsrTensor::from_dense(&dense_cpu)?;
    let csr_gpu = SparseCsrTensor::from_dense(&dense_gpu)?;
    let m1_cpu = Tensor::from_f32(&[0.5; 12], &[4, 3], Device::Cpu)?;
    let m2_cpu = Tensor::from_f32(&[0.25; 12], &[3, 4], Device::Cpu)?;
    let m1_gpu = m1_cpu.to_device(Device::Igpu)?;
    let m2_gpu = m2_cpu.to_device(Device::Igpu)?;
    let s_cpu = sampled_addmm(&csr_cpu, &m1_cpu, &m2_cpu, 1.5, 2.0)?;
    let before_sampled = fire_backend::execution_stats();
    let s_gpu = sampled_addmm(&csr_gpu, &m1_gpu, &m2_gpu, 1.5, 2.0)?;
    let after_sampled = fire_backend::execution_stats();
    assert!(
        after_sampled.igpu_ops > before_sampled.igpu_ops,
        "sampled_addmm on Igpu must execute natively (before={}, after={})",
        before_sampled.igpu_ops,
        after_sampled.igpu_ops
    );
    assert_eq!(
        after_sampled.cpu_fallback_ops, before_sampled.cpu_fallback_ops,
        "sampled_addmm on Igpu must run with zero CPU fallback"
    );
    assert_eq!(s_gpu.device(), Device::Igpu);
    assert_close_f32(
        "igpu_sampled_addmm",
        &s_gpu.values().to_f32_vec()?,
        &s_cpu.values().to_f32_vec()?,
        1e-4,
    );

    let m1_gpu_rg = m1_gpu.detach().with_requires_grad(true);
    let s_gpu_rg = sampled_addmm(&csr_gpu, &m1_gpu_rg, &m2_gpu, 1.5, 2.0)?;
    let loss_s_gpu = s_gpu_rg.values().sum_dims(&[], false)?;
    let before_sampled_bwd = fire_backend::execution_stats();
    loss_s_gpu.backward()?;
    let after_sampled_bwd = fire_backend::execution_stats();
    assert!(
        after_sampled_bwd.igpu_ops > before_sampled_bwd.igpu_ops,
        "sampled_addmm backward wrt mat1 on Igpu must execute natively"
    );
    assert_eq!(
        after_sampled_bwd.cpu_fallback_ops, before_sampled_bwd.cpu_fallback_ops,
        "sampled_addmm backward wrt mat1 on Igpu must run with zero CPU fallback"
    );

    // 2:4 semi-structured on Igpu (forward + native dispatch telemetry)
    let semi_gpu = SparseSemiStructuredTensor::from_dense(&dense_gpu, false)?;
    let rhs_gpu_det = rhs_gpu.detach();
    let before_semi = fire_backend::execution_stats();
    let semi_out = semi_structured_mm(&semi_gpu, &rhs_gpu_det)?;
    let after_semi = fire_backend::execution_stats();
    assert!(
        after_semi.igpu_ops > before_semi.igpu_ops,
        "semi_structured_mm on Igpu must execute natively (before={}, after={})",
        before_semi.igpu_ops,
        after_semi.igpu_ops
    );
    assert_eq!(
        after_semi.cpu_fallback_ops, before_semi.cpu_fallback_ops,
        "semi_structured_mm on Igpu must run with zero CPU fallback"
    );
    assert_eq!(semi_out.device(), Device::Igpu);
    assert_close_f32("igpu_semi_mm", &semi_out.to_f32_vec()?, &ref_out, 1e-4);
    Ok(())
}
