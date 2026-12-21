use fire_tensor::autograd::grad_ext;
use fire_tensor::{gradcheck, GradcheckConfig, Tensor};
use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::csr::SparseCsrTensor;

use super::{bsc_mm, bsr_addmm, bsr_mm, sampled_addmm, SparseBscTensor, SparseBsrTensor};

pub(super) fn assert_close_f64(label: &str, got: &[f64], expected: &[f64], tol: f64) {
    assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
    for (i, (&g, &e)) in got.iter().zip(expected).enumerate() {
        assert!(
            (g - e).abs() <= tol,
            "{label}[{i}]: got {g:.15}, expected {e:.15} (diff={}, tol={tol})",
            (g - e).abs()
        );
    }
}

pub(super) fn assert_close_f32(label: &str, got: &[f32], expected: &[f32], tol: f32) {
    assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
    for (i, (&g, &e)) in got.iter().zip(expected).enumerate() {
        assert!(
            (g - e).abs() <= tol,
            "{label}[{i}]: got {g}, expected {e} (diff={}, tol={tol})",
            (g - e).abs()
        );
    }
}

#[test]
fn bsr_validation_checks_all_invariants() -> FireResult<()> {
    let crow = Tensor::from_i64(&[0, 1, 2], &[3], Device::Cpu)?;
    let col = Tensor::from_i64(&[1, 0], &[2], Device::Cpu)?;
    let vals = Tensor::from_f32(&[1.0; 12], &[2, 2, 3], Device::Cpu)?;

    // Valid [4, 6] with blocksize (2, 3)
    let bsr = SparseBsrTensor::new(crow.clone(), col.clone(), vals.clone(), Shape::new(&[4, 6]))?;
    assert_eq!(bsr.shape().dims(), &[4, 6]);
    assert_eq!(bsr.blocksize(), (2, 3));
    assert_eq!(bsr.nnz_blocks(), 2);
    assert_eq!(bsr.dtype(), DType::F32);
    assert_eq!(bsr.device(), Device::Cpu);
    assert_eq!(bsr.crow_indices().dtype(), DType::I64);
    assert_eq!(bsr.col_indices().dtype(), DType::I64);

    // M % R != 0 or K % C != 0
    assert!(matches!(
        SparseBsrTensor::new(crow.clone(), col.clone(), vals.clone(), Shape::new(&[5, 6])),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        SparseBsrTensor::new(crow.clone(), col.clone(), vals.clone(), Shape::new(&[4, 5])),
        Err(FireError::InvalidArgument(_))
    ));

    // crow[0] != 0
    let bad_start = Tensor::from_i64(&[1, 1, 2], &[3], Device::Cpu)?;
    assert!(matches!(
        SparseBsrTensor::new(bad_start, col.clone(), vals.clone(), Shape::new(&[4, 6])),
        Err(FireError::InvalidArgument(_))
    ));

    // Non-monotonic crow
    let non_mono = Tensor::from_i64(&[0, 2, 1], &[3], Device::Cpu)?;
    assert!(matches!(
        SparseBsrTensor::new(non_mono, col.clone(), vals.clone(), Shape::new(&[4, 6])),
        Err(FireError::InvalidArgument(_))
    ));

    // crow[last] != nnz_blocks
    let bad_end = Tensor::from_i64(&[0, 1, 3], &[3], Device::Cpu)?;
    assert!(matches!(
        SparseBsrTensor::new(bad_end, col.clone(), vals.clone(), Shape::new(&[4, 6])),
        Err(FireError::InvalidArgument(_))
    ));

    // col >= K/C (K=3, C=3 => kb=1, col=1 is OOB)
    assert!(matches!(
        SparseBsrTensor::new(crow.clone(), col.clone(), vals.clone(), Shape::new(&[4, 3])),
        Err(FireError::OutOfBounds(_))
    ));

    // Wrong values rank
    let vals_2d = Tensor::from_f32(&[1.0; 12], &[2, 6], Device::Cpu)?;
    assert!(matches!(
        SparseBsrTensor::new(crow, col, vals_2d, Shape::new(&[4, 6])),
        Err(FireError::ShapeMismatch(_))
    ));

    // Zero blocksize dimension in from_dense
    let dense = Tensor::zeros(&[4, 6], DType::F32, Device::Cpu)?;
    assert!(matches!(
        SparseBsrTensor::from_dense(&dense, (0, 3)),
        Err(FireError::InvalidArgument(_))
    ));

    // Empty (all-zero) BSR preserves zero gradients
    let z_dense = Tensor::zeros(&[4, 6], DType::F64, Device::Cpu)?.with_requires_grad(true);
    let z_bsr = SparseBsrTensor::from_dense(&z_dense, (2, 3))?;
    assert_eq!(z_bsr.nnz_blocks(), 0);
    let z_rhs = Tensor::ones(&[6, 2], DType::F64, Device::Cpu)?.with_requires_grad(true);
    let z_out = bsr_mm(&z_bsr, &z_rhs)?;
    assert_eq!(z_out.dims(), &[4, 2]);
    z_out.sum_dims(&[], false)?.backward()?;
    assert_close_f64(
        "empty_bsr_grad_rhs",
        &z_rhs
            .grad()
            .ok_or_else(|| FireError::BackendError("missing grad".into()))?
            .to_f64_vec()?,
        &[0.0; 12],
        1e-14,
    );
    Ok(())
}

#[test]
fn bsr_from_dense_to_dense_dtypes_meta_and_gradcheck() -> FireResult<()> {
    // [4, 6] with blocksize (2, 3): block (0,0) all zeros, (0,1) nonzero, (1,0) nonzero, (1,1) all zeros
    let dense_data: Vec<f64> = vec![
        0.0, 0.0, 0.0, 1.5, 0.0, -2.0, // row 0
        0.0, 0.0, 0.0, 0.0, 3.0, 0.5, // row 1
        -1.0, 2.0, 0.0, 0.0, 0.0, 0.0, // row 2
        0.0, 0.0, 4.0, 0.0, 0.0, 0.0, // row 3
    ];
    let dense = Tensor::from_f64(&dense_data, &[4, 6], Device::Cpu)?;
    let bsr = SparseBsrTensor::from_dense(&dense, (2, 3))?;
    assert_eq!(bsr.nnz_blocks(), 2);
    assert_eq!(bsr.crow_indices().dtype(), DType::I64);
    assert_eq!(bsr.col_indices().dtype(), DType::I64);
    assert_eq!(bsr.crow_indices().to_i64_vec()?, vec![0, 1, 2]);
    assert_eq!(bsr.col_indices().to_i64_vec()?, vec![1, 0]);
    assert_eq!(bsr.values().dims(), &[2, 2, 3]);
    assert_close_f64(
        "bsr_roundtrip_f64",
        &bsr.to_dense()?.to_f64_vec()?,
        &dense_data,
        1e-14,
    );

    // Multi-dtype support: F32, F16, BF16
    for dt in [DType::F32, DType::F16, DType::BF16] {
        let d_dt = dense.to_dtype(dt)?;
        let b_dt = SparseBsrTensor::from_dense(&d_dt, (2, 3))?;
        assert_eq!(b_dt.dtype(), dt);
        assert_eq!(b_dt.nnz_blocks(), 2);
        let rt = b_dt.to_dense()?;
        assert_eq!(rt.dtype(), dt);
        assert_close_f32(
            "bsr_roundtrip_dt",
            &rt.to_f32_vec()?,
            &d_dt.to_f32_vec()?,
            1e-3,
        );

        let rhs = Tensor::from_f32(&[0.5; 12], &[6, 2], Device::Cpu)?.to_dtype(dt)?;
        let mm_out = bsr_mm(&b_dt, &rhs)?;
        assert_eq!(mm_out.dtype(), dt);
        let ref_out = d_dt
            .to_dtype(DType::F32)?
            .matmul(&rhs.to_dtype(DType::F32)?)?;
        assert_close_f32(
            "bsr_mm_dt",
            &mm_out.to_f32_vec()?,
            &ref_out.to_f32_vec()?,
            5e-2,
        );
    }

    // Meta device support
    let m_dense = Tensor::zeros(&[4, 6], DType::F32, Device::Meta)?.with_requires_grad(true);
    let m_bsr = SparseBsrTensor::from_dense(&m_dense, (2, 3))?;
    assert_eq!(m_bsr.device(), Device::Meta);
    assert_eq!(m_bsr.blocksize(), (2, 3));
    assert_eq!(m_bsr.crow_indices().dims(), &[3]);
    assert_eq!(m_bsr.to_dense()?.dims(), &[4, 6]);
    let m_rhs = Tensor::zeros(&[6, 5], DType::F32, Device::Meta)?.with_requires_grad(true);
    let m_out = bsr_mm(&m_bsr, &m_rhs)?;
    assert_eq!(m_out.device(), Device::Meta);
    assert_eq!(m_out.dims(), &[4, 5]);
    assert!(m_out.requires_grad());

    // F64 gradcheck for bsr_mm and bsr_addmm wrt all inputs
    let crow = bsr.crow_indices().clone();
    let col = bsr.col_indices().clone();
    let vals = bsr.values().detach().with_requires_grad(true);
    let rhs = Tensor::from_f64(
        &[
            0.3, -1.2, 0.8, //
            -0.5, 0.9, 1.1, //
            1.4, -0.4, 0.2, //
            -0.7, 0.6, -1.3, //
            0.25, 1.5, -0.8, //
            -1.1, 0.4, 0.9,
        ],
        &[6, 3],
        Device::Cpu,
    )?
    .with_requires_grad(true);

    let out_bsr = bsr_mm(&bsr, &rhs)?;
    let out_ref = dense.matmul(&rhs)?;
    assert_close_f64(
        "bsr_mm_f64",
        &out_bsr.to_f64_vec()?,
        &out_ref.to_f64_vec()?,
        1e-12,
    );

    gradcheck(
        |ins| {
            let s = SparseBsrTensor::new(
                crow.clone(),
                col.clone(),
                ins[0].clone(),
                Shape::new(&[4, 6]),
            )?;
            bsr_mm(&s, &ins[1])
        },
        &[&vals, &rhs],
        GradcheckConfig::default(),
    )?;

    // Gradcheck to_dense wrt BSR values
    gradcheck(
        |ins| {
            SparseBsrTensor::new(
                crow.clone(),
                col.clone(),
                ins[0].clone(),
                Shape::new(&[4, 6]),
            )?
            .to_dense()
        },
        &[&vals],
        GradcheckConfig::default(),
    )?;

    // bsr_addmm with broadcastable [3] bias and non-unit beta/alpha
    let bias = Tensor::from_f64(&[0.7, -0.4, 1.2], &[3], Device::Cpu)?.with_requires_grad(true);
    let addmm_out = bsr_addmm(&bias, &bsr, &rhs, 1.75, -0.6)?;
    let addmm_ref = bias.addmm(&dense, &rhs, 1.75, -0.6)?;
    assert_close_f64(
        "bsr_addmm_f64",
        &addmm_out.to_f64_vec()?,
        &addmm_ref.to_f64_vec()?,
        1e-12,
    );

    gradcheck(
        |ins| {
            let s = SparseBsrTensor::new(
                crow.clone(),
                col.clone(),
                ins[1].clone(),
                Shape::new(&[4, 6]),
            )?;
            bsr_addmm(&ins[0], &s, &ins[2], 1.75, -0.6)
        },
        &[&bias, &vals, &rhs],
        GradcheckConfig::default(),
    )?;

    // bsr_addmm with beta = 0.0 ignores NaN bias even when bias requires_grad
    let nan_bias = Tensor::from_f64(&[f64::NAN, f64::NAN, f64::NAN], &[3], Device::Cpu)?
        .with_requires_grad(true);
    let out_b0 = bsr_addmm(&nan_bias, &bsr, &rhs, 0.0, 2.0)?;
    for v in out_b0.to_f64_vec()? {
        assert!(v.is_finite(), "beta=0.0 must ignore NaN bias, got {v}");
    }
    out_b0.sum_dims(&[], false)?.backward()?;
    assert_close_f64(
        "bsr_addmm_beta0_bias_grad",
        &nan_bias
            .grad()
            .ok_or_else(|| FireError::BackendError("missing grad".into()))?
            .to_f64_vec()?,
        &[0.0, 0.0, 0.0],
        1e-14,
    );

    // Second-order create_graph check for bsr_mm
    let v2 = vals.detach().with_requires_grad(true);
    let r2 = rhs.detach().with_requires_grad(true);
    let s2 = SparseBsrTensor::new(crow, col, v2.clone(), Shape::new(&[4, 6]))?;
    let y2 = bsr_mm(&s2, &r2)?;
    let loss2 = y2.mul(&y2)?.sum_dims(&[], false)?;
    let g1 = grad_ext(
        &[loss2],
        std::slice::from_ref(&v2),
        None,
        false,
        true,
        false,
    )?[0]
        .clone()
        .ok_or_else(|| FireError::BackendError("missing g1".into()))?;
    assert!(g1.requires_grad());
    let g2 = grad_ext(
        &[g1.sum_dims(&[], false)?],
        &[v2],
        None,
        false,
        false,
        false,
    )?[0]
        .clone()
        .ok_or_else(|| FireError::BackendError("missing g2".into()))?;
    assert_eq!(g2.dims(), &[2, 2, 3]);
    Ok(())
}

#[test]
fn bsc_validation_conversions_mm_and_gradcheck() -> FireResult<()> {
    let dense_data: Vec<f64> = vec![
        0.0, 0.0, 1.2, -0.5, 0.0, 0.0, // row 0
        0.0, 0.0, 0.3, 2.1, 0.0, 0.0, // row 1
        -1.5, 0.8, 0.0, 0.0, 3.0, -0.4, // row 2
        0.6, 1.9, 0.0, 0.0, -2.0, 0.7, // row 3
    ];
    let dense = Tensor::from_f64(&dense_data, &[4, 6], Device::Cpu)?;
    let bsc = SparseBscTensor::from_dense(&dense, (2, 2))?;
    assert_eq!(bsc.nnz_blocks(), 3);
    assert_eq!(bsc.blocksize(), (2, 2));
    assert_eq!(bsc.ccol_indices().dtype(), DType::I64);
    assert_eq!(bsc.row_indices().dtype(), DType::I64);
    assert_eq!(bsc.ccol_indices().to_i64_vec()?, vec![0, 1, 2, 3]);
    assert_eq!(bsc.row_indices().to_i64_vec()?, vec![1, 0, 1]);
    assert_close_f64(
        "bsc_to_dense",
        &bsc.to_dense()?.to_f64_vec()?,
        &dense_data,
        1e-14,
    );

    // BSC -> BSR -> BSC round-trip
    let bsr = bsc.to_bsr()?;
    assert_eq!(bsr.nnz_blocks(), 3);
    assert_close_f64(
        "bsc_to_bsr_dense",
        &bsr.to_dense()?.to_f64_vec()?,
        &dense_data,
        1e-14,
    );
    let bsc2 = bsr.to_bsc()?;
    assert_eq!(
        bsc2.ccol_indices().to_i64_vec()?,
        bsc.ccol_indices().to_i64_vec()?
    );
    assert_eq!(
        bsc2.row_indices().to_i64_vec()?,
        bsc.row_indices().to_i64_vec()?
    );
    assert_close_f64(
        "bsc_roundtrip_vals",
        &bsc2.values().to_f64_vec()?,
        &bsc.values().to_f64_vec()?,
        1e-14,
    );

    // bsc_mm forward parity and F64 gradcheck wrt BOTH bsc.values() and dense
    let rhs = Tensor::from_f64(
        &[
            0.5, -0.3, //
            1.2, 0.7, //
            -0.8, 1.4, //
            0.9, -1.1, //
            -0.4, 0.6, //
            1.3, -0.2,
        ],
        &[6, 2],
        Device::Cpu,
    )?
    .with_requires_grad(true);

    let out_bsc = bsc_mm(&bsc, &rhs)?;
    let out_ref = dense.matmul(&rhs)?;
    assert_close_f64(
        "bsc_mm_f64",
        &out_bsc.to_f64_vec()?,
        &out_ref.to_f64_vec()?,
        1e-12,
    );

    let ccol = bsc.ccol_indices().clone();
    let rows = bsc.row_indices().clone();
    let vals = bsc.values().detach().with_requires_grad(true);
    gradcheck(
        |ins| {
            let s = SparseBscTensor::new(
                ccol.clone(),
                rows.clone(),
                ins[0].clone(),
                Shape::new(&[4, 6]),
            )?;
            bsc_mm(&s, &ins[1])
        },
        &[&vals, &rhs],
        GradcheckConfig::default(),
    )?;

    // Validation rejects non-monotonic ccol and OOB row
    assert!(matches!(
        SparseBscTensor::new(
            Tensor::from_i64(&[0, 2, 1, 3], &[4], Device::Cpu)?,
            rows.clone(),
            vals.detach(),
            Shape::new(&[4, 6]),
        ),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        SparseBscTensor::new(
            ccol,
            Tensor::from_i64(&[1, 2, 1], &[3], Device::Cpu)?,
            vals.detach(),
            Shape::new(&[4, 6]),
        ),
        Err(FireError::OutOfBounds(_))
    ));

    // Meta dry-run for bsc_mm with nnz_blocks > 0
    let m_ccol = Tensor::zeros(&[4], DType::I64, Device::Meta)?;
    let m_rows = Tensor::zeros(&[2], DType::I64, Device::Meta)?;
    let m_vals = Tensor::zeros(&[2, 2, 2], DType::F32, Device::Meta)?.with_requires_grad(true);
    let m_bsc = SparseBscTensor::new(m_ccol, m_rows, m_vals, Shape::new(&[4, 6]))?;
    let m_rhs = Tensor::zeros(&[6, 3], DType::F32, Device::Meta)?.with_requires_grad(true);
    let m_out = bsc_mm(&m_bsc, &m_rhs)?;
    assert_eq!(m_out.device(), Device::Meta);
    assert_eq!(m_out.dims(), &[4, 3]);
    assert!(m_out.requires_grad());
    Ok(())
}

#[test]
fn sampled_addmm_parity_edge_cases_and_gradcheck() -> FireResult<()> {
    // Sparsity pattern on [3, 4]:
    // row 0: cols 0, 3
    // row 1: (empty)
    // row 2: cols 1, 2, 3
    let crow = Tensor::from_i64(&[0, 2, 2, 5], &[4], Device::Cpu)?;
    let col = Tensor::from_i64(&[0, 3, 1, 2, 3], &[5], Device::Cpu)?;
    let in_vals =
        Tensor::from_f64(&[1.2, -0.8, 0.5, 2.3, -1.1], &[5], Device::Cpu)?.with_requires_grad(true);
    let input = SparseCsrTensor::new(
        crow.clone(),
        col.clone(),
        in_vals.clone(),
        Shape::new(&[3, 4]),
    )?;

    let mat1 = Tensor::from_f64(
        &[
            0.7, -1.2, 0.4, //
            1.5, 0.3, -0.9, //
            -0.6, 1.1, 0.8,
        ],
        &[3, 3],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    let mat2 = Tensor::from_f64(
        &[
            1.0, -0.5, 0.2, 0.9, //
            -0.4, 1.3, -0.7, 0.6, //
            0.8, 0.1, 1.2, -1.4,
        ],
        &[3, 4],
        Device::Cpu,
    )?
    .with_requires_grad(true);

    let beta = 1.5;
    let alpha = -0.75;
    let out = sampled_addmm(&input, &mat1, &mat2, beta, alpha)?;

    // Preserves exact CSR structure
    assert_eq!(out.crow_indices().to_i64_vec()?, vec![0, 2, 2, 5]);
    assert_eq!(out.col_indices().to_i64_vec()?, vec![0, 3, 1, 2, 3]);
    assert_eq!(out.shape().dims(), &[3, 4]);

    // Reference: mask dense (alpha * mat1 @ mat2 + beta * input_dense) at pattern
    let prod_dense = mat1.matmul(&mat2)?.to_f64_vec()?;
    let iv = in_vals.to_f64_vec()?;
    let coords = [(0usize, 0usize), (0, 3), (2, 1), (2, 2), (2, 3)];
    let expected_vals: Vec<f64> = coords
        .iter()
        .enumerate()
        .map(|(p, &(r, c))| alpha * prod_dense[r * 4 + c] + beta * iv[p])
        .collect();
    assert_close_f64(
        "sampled_addmm_vals",
        &out.values().to_f64_vec()?,
        &expected_vals,
        1e-12,
    );

    // Full F64 gradcheck wrt input.values(), mat1, and mat2 simultaneously
    gradcheck(
        |ins| {
            let sp = SparseCsrTensor::new(
                crow.clone(),
                col.clone(),
                ins[0].clone(),
                Shape::new(&[3, 4]),
            )?;
            sampled_addmm(&sp, &ins[1], &ins[2], beta, alpha)?
                .values()
                .clone_tensor()
        },
        &[&in_vals, &mat1, &mat2],
        GradcheckConfig::default(),
    )?;

    // Also gradcheck through to_dense() and with beta=0.0
    gradcheck(
        |ins| {
            let sp = SparseCsrTensor::new(
                crow.clone(),
                col.clone(),
                ins[0].clone(),
                Shape::new(&[3, 4]),
            )?;
            sampled_addmm(&sp, &ins[1], &ins[2], 0.0, 2.0)?.to_dense()
        },
        &[&in_vals, &mat1, &mat2],
        GradcheckConfig::default(),
    )?;

    // beta = 0.0 ignores NaN in input.values()
    let nan_in = SparseCsrTensor::new(
        crow.clone(),
        col.clone(),
        Tensor::from_f64(&[f64::NAN; 5], &[5], Device::Cpu)?,
        Shape::new(&[3, 4]),
    )?;
    let out_b0 = sampled_addmm(&nan_in, &mat1, &mat2, 0.0, 1.0)?;
    for v in out_b0.values().to_f64_vec()? {
        assert!(
            v.is_finite(),
            "sampled_addmm beta=0.0 must ignore NaN input"
        );
    }

    // Second-order create_graph check on sampled_addmm wrt mat1
    let m1_h = mat1.detach().with_requires_grad(true);
    let m2_h = mat2.detach().with_requires_grad(true);
    let in_h = SparseCsrTensor::new(
        crow,
        col,
        in_vals.detach().with_requires_grad(true),
        Shape::new(&[3, 4]),
    )?;
    let s_out = sampled_addmm(&in_h, &m1_h, &m2_h, 1.0, 1.0)?;
    let loss = s_out.values().mul(s_out.values())?.sum_dims(&[], false)?;
    let g1 = grad_ext(
        &[loss],
        std::slice::from_ref(&m1_h),
        None,
        false,
        true,
        false,
    )?[0]
        .clone()
        .ok_or_else(|| FireError::BackendError("missing g1".into()))?;
    assert!(g1.requires_grad());
    let g2 = grad_ext(
        &[g1.sum_dims(&[], false)?],
        &[m1_h],
        None,
        false,
        false,
        false,
    )?[0]
        .clone()
        .ok_or_else(|| FireError::BackendError("missing g2".into()))?;
    assert_eq!(g2.dims(), &[3, 3]);

    // Shape mismatch check
    let bad_m2 = Tensor::zeros(&[2, 4], DType::F64, Device::Cpu)?;
    assert!(matches!(
        sampled_addmm(&input, &mat1, &bad_m2, 1.0, 1.0),
        Err(FireError::ShapeMismatch(_))
    ));
    Ok(())
}

#[test]
fn bsr_bsc_duplicate_block_coords_and_lane_overflow_rejected() -> FireResult<()> {
    // BSR: duplicate block col within the same block row
    let crow_dup = Tensor::from_i64(&[0, 2, 2], &[3], Device::Cpu)?;
    let col_dup = Tensor::from_i64(&[1, 1], &[2], Device::Cpu)?;
    let vals_2 = Tensor::from_f32(&[1.0; 12], &[2, 2, 3], Device::Cpu)?;
    assert!(matches!(
        SparseBsrTensor::new(crow_dup, col_dup, vals_2.clone(), Shape::new(&[4, 6])),
        Err(FireError::InvalidArgument(_))
    ));

    // BSR: non-adjacent duplicate block col within the same block row
    let crow_nonadj = Tensor::from_i64(&[0, 3], &[2], Device::Cpu)?;
    let col_nonadj = Tensor::from_i64(&[0, 2, 0], &[3], Device::Cpu)?;
    let vals_3 = Tensor::from_f32(&[1.0; 18], &[3, 2, 3], Device::Cpu)?;
    assert!(matches!(
        SparseBsrTensor::new(crow_nonadj, col_nonadj, vals_3.clone(), Shape::new(&[2, 9])),
        Err(FireError::InvalidArgument(_))
    ));

    // BSR: lane count (3) exceeds kb (2)
    let crow_over = Tensor::from_i64(&[0, 3, 3], &[3], Device::Cpu)?;
    let col_over = Tensor::from_i64(&[0, 1, 0], &[3], Device::Cpu)?;
    assert!(matches!(
        SparseBsrTensor::new(crow_over, col_over, vals_3, Shape::new(&[4, 6])),
        Err(FireError::InvalidArgument(_))
    ));

    // BSR: same block col in *different* block rows and unsorted unique cols in one row succeed
    let crow_ok_diff = Tensor::from_i64(&[0, 1, 2], &[3], Device::Cpu)?;
    let col_ok_diff = Tensor::from_i64(&[1, 1], &[2], Device::Cpu)?;
    assert!(SparseBsrTensor::new(
        crow_ok_diff,
        col_ok_diff,
        vals_2.clone(),
        Shape::new(&[4, 6])
    )
    .is_ok());

    let crow_ok_unsorted = Tensor::from_i64(&[0, 2], &[2], Device::Cpu)?;
    let col_ok_unsorted = Tensor::from_i64(&[2, 0], &[2], Device::Cpu)?;
    assert!(SparseBsrTensor::new(
        crow_ok_unsorted,
        col_ok_unsorted,
        vals_2.clone(),
        Shape::new(&[2, 9])
    )
    .is_ok());

    // BSC: duplicate block row within the same block column
    let ccol_dup = Tensor::from_i64(&[0, 2, 2], &[3], Device::Cpu)?;
    let row_dup = Tensor::from_i64(&[0, 0], &[2], Device::Cpu)?;
    assert!(matches!(
        SparseBscTensor::new(ccol_dup, row_dup, vals_2.clone(), Shape::new(&[4, 6])),
        Err(FireError::InvalidArgument(_))
    ));

    // BSC: lane count (3) exceeds mb (2)
    let ccol_over = Tensor::from_i64(&[0, 3, 3], &[3], Device::Cpu)?;
    let row_over = Tensor::from_i64(&[0, 1, 0], &[3], Device::Cpu)?;
    let vals_3b = Tensor::from_f32(&[1.0; 18], &[3, 2, 3], Device::Cpu)?;
    assert!(matches!(
        SparseBscTensor::new(ccol_over, row_over, vals_3b, Shape::new(&[4, 6])),
        Err(FireError::InvalidArgument(_))
    ));

    // BSC: same block row in distinct block columns succeeds
    let ccol_ok = Tensor::from_i64(&[0, 1, 2], &[3], Device::Cpu)?;
    let row_ok = Tensor::from_i64(&[1, 1], &[2], Device::Cpu)?;
    assert!(SparseBscTensor::new(ccol_ok, row_ok, vals_2, Shape::new(&[4, 6])).is_ok());
    Ok(())
}

#[test]
fn bsr_mm_ieee754_zero_and_bsr_addmm_alpha_zero_and_bsc_empty() -> FireResult<()> {
    // [M1] Explicit 0.0 inside a stored BSR block obeys IEEE-754 0.0 * Inf = NaN
    let crow = Tensor::from_i64(&[0, 1], &[2], Device::Cpu)?;
    let col = Tensor::from_i64(&[0], &[1], Device::Cpu)?;
    let vals = Tensor::from_f64(&[0.0, 2.0, 1.0, 0.0], &[1, 2, 2], Device::Cpu)?;
    let bsr = SparseBsrTensor::new(crow, col, vals, Shape::new(&[2, 2]))?;
    let rhs_inf = Tensor::from_f64(&[f64::INFINITY, 1.0, 3.0, 4.0], &[2, 2], Device::Cpu)?;
    let out = bsr_mm(&bsr, &rhs_inf)?;
    let out_v = out.to_f64_vec()?;
    assert!(
        out_v[0].is_nan(),
        "explicit 0.0 * Inf inside BSR block must produce NaN, got {}",
        out_v[0]
    );
    assert!((out_v[1] - 8.0).abs() < 1e-12);

    // [M2] bsr_addmm alpha == 0.0 short-circuits before bsr_mm (both beta == 0.0 and beta != 0.0)
    let crow_nan = Tensor::from_i64(&[0, 1], &[2], Device::Cpu)?;
    let col_nan = Tensor::from_i64(&[0], &[1], Device::Cpu)?;
    let vals_nan = Tensor::from_f64(
        &[f64::NAN, 1.0, 2.0, f64::INFINITY],
        &[1, 2, 2],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    let bsr_nan = SparseBsrTensor::new(
        crow_nan.clone(),
        col_nan.clone(),
        vals_nan.clone(),
        Shape::new(&[2, 2]),
    )?;
    let dense_nan = Tensor::from_f64(&[f64::INFINITY, 1.0, f64::NAN, 2.0], &[2, 2], Device::Cpu)?
        .with_requires_grad(true);
    let input_nan =
        Tensor::from_f64(&[f64::NAN, f64::INFINITY], &[2], Device::Cpu)?.with_requires_grad(true);

    // alpha == 0.0, beta == 0.0: exact zeros output & exact zero grads
    let y00 = bsr_addmm(&input_nan, &bsr_nan, &dense_nan, 0.0, 0.0)?;
    assert_close_f64("bsr_addmm_a0_b0", &y00.to_f64_vec()?, &[0.0; 4], 1e-14);
    y00.sum_dims(&[], false)?.backward()?;
    assert_close_f64(
        "a0_b0_gin",
        &input_nan
            .grad()
            .ok_or_else(|| FireError::BackendError("missing grad".into()))?
            .to_f64_vec()?,
        &[0.0, 0.0],
        1e-14,
    );
    assert_close_f64(
        "a0_b0_gval",
        &vals_nan
            .grad()
            .ok_or_else(|| FireError::BackendError("missing grad".into()))?
            .to_f64_vec()?,
        &[0.0; 4],
        1e-14,
    );
    assert_close_f64(
        "a0_b0_gdense",
        &dense_nan
            .grad()
            .ok_or_else(|| FireError::BackendError("missing grad".into()))?
            .to_f64_vec()?,
        &[0.0; 4],
        1e-14,
    );

    // alpha == 0.0, beta == 2.5 with broadcastable input [2] -> [2, 2]
    let input_ok = Tensor::from_f64(&[1.5, -2.0], &[2], Device::Cpu)?.with_requires_grad(true);
    let vals_nan2 = vals_nan.detach().with_requires_grad(true);
    let bsr_nan2 = SparseBsrTensor::new(crow_nan, col_nan, vals_nan2.clone(), Shape::new(&[2, 2]))?;
    let dense_nan2 = dense_nan.detach().with_requires_grad(true);
    let y0b = bsr_addmm(&input_ok, &bsr_nan2, &dense_nan2, 2.5, 0.0)?;
    assert_close_f64(
        "bsr_addmm_a0_b25",
        &y0b.to_f64_vec()?,
        &[3.75, -5.0, 3.75, -5.0],
        1e-14,
    );
    y0b.sum_dims(&[], false)?.backward()?;
    // Each col element of [2] is broadcast across 2 rows => grad_input = [2 * 2.5, 2 * 2.5] = [5.0, 5.0]
    assert_close_f64(
        "a0_b25_gin",
        &input_ok
            .grad()
            .ok_or_else(|| FireError::BackendError("missing grad".into()))?
            .to_f64_vec()?,
        &[5.0, 5.0],
        1e-14,
    );
    assert_close_f64(
        "a0_b25_gval",
        &vals_nan2
            .grad()
            .ok_or_else(|| FireError::BackendError("missing grad".into()))?
            .to_f64_vec()?,
        &[0.0; 4],
        1e-14,
    );
    assert_close_f64(
        "a0_b25_gdense",
        &dense_nan2
            .grad()
            .ok_or_else(|| FireError::BackendError("missing grad".into()))?
            .to_f64_vec()?,
        &[0.0; 4],
        1e-14,
    );

    // [m2] bsc_mm empty short-circuit on CPU with autograd
    let empty_bsc =
        SparseBscTensor::from_dense(&Tensor::zeros(&[4, 6], DType::F64, Device::Cpu)?, (2, 3))?;
    let rhs_rg = Tensor::ones(&[6, 2], DType::F64, Device::Cpu)?.with_requires_grad(true);
    let bsc_empty_out = bsc_mm(&empty_bsc, &rhs_rg)?;
    assert_eq!(bsc_empty_out.dims(), &[4, 2]);
    assert_close_f64("bsc_empty", &bsc_empty_out.to_f64_vec()?, &[0.0; 8], 1e-14);
    bsc_empty_out.sum_dims(&[], false)?.backward()?;
    assert_close_f64(
        "bsc_empty_grad",
        &rhs_rg
            .grad()
            .ok_or_else(|| FireError::BackendError("missing grad".into()))?
            .to_f64_vec()?,
        &[0.0; 12],
        1e-14,
    );
    Ok(())
}

#[test]
fn sampled_addmm_f64_non_dyadic_and_f16_bf16_higher_order() -> FireResult<()> {
    let crow = Tensor::from_i64(&[0, 1, 2], &[3], Device::Cpu)?;
    let col = Tensor::from_i64(&[1, 0], &[2], Device::Cpu)?;
    let vals = Tensor::from_f64(&[1.0, -2.0], &[2], Device::Cpu)?;
    let sp = SparseCsrTensor::new(crow.clone(), col.clone(), vals, Shape::new(&[2, 2]))?;
    let m1 = Tensor::from_f64(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?;
    let m2 = Tensor::from_f64(&[5.0, 6.0, 7.0, 8.0], &[2, 2], Device::Cpu)?;

    // Non-dyadic F64 beta/alpha preserves full f64 precision via host fallback
    let beta = 0.1f64;
    let alpha = 0.3f64;
    let out = sampled_addmm(&sp, &m1, &m2, beta, alpha)?;
    let expected = [
        beta * 1.0 + alpha * (1.0 * 6.0 + 2.0 * 8.0),
        beta * (-2.0) + alpha * (3.0 * 5.0 + 4.0 * 7.0),
    ];
    assert_close_f64(
        "sampled_f64_nondyadic",
        &out.values().to_f64_vec()?,
        &expected,
        1e-14,
    );

    // [m1] Higher-order create_graph = true on F16 and BF16 via F32 upcast
    for dt in [DType::F16, DType::BF16] {
        let v_dt = Tensor::from_f32(&[1.0, -2.0], &[2], Device::Cpu)?
            .to_dtype(dt)?
            .with_requires_grad(true);
        let m1_dt = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?
            .to_dtype(dt)?
            .with_requires_grad(true);
        let m2_dt = Tensor::from_f32(&[0.5, -1.0, 1.5, 0.25], &[2, 2], Device::Cpu)?
            .to_dtype(dt)?
            .with_requires_grad(true);
        let sp_dt = SparseCsrTensor::new(crow.clone(), col.clone(), v_dt, Shape::new(&[2, 2]))?;
        let y_dt = sampled_addmm(&sp_dt, &m1_dt, &m2_dt, 1.0, 1.0)?;
        let loss_dt = y_dt.values().mul(y_dt.values())?.sum_dims(&[], false)?;
        let g1 = grad_ext(
            &[loss_dt],
            std::slice::from_ref(&m1_dt),
            None,
            false,
            true,
            false,
        )?[0]
            .clone()
            .ok_or_else(|| FireError::BackendError("missing g1".into()))?;
        assert_eq!(g1.dtype(), dt);
        assert!(
            g1.requires_grad(),
            "sampled_addmm {dt} create_graph=true must keep g1 differentiable"
        );
        let g2 = grad_ext(
            &[g1.sum_dims(&[], false)?],
            &[m1_dt],
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .ok_or_else(|| FireError::BackendError("missing g2".into()))?;
        assert_eq!(g2.dtype(), dt);
        assert_eq!(g2.dims(), &[2, 2]);
    }
    Ok(())
}
